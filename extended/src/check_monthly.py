import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from holm import holm
from scipy.stats import t
from traffic import fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inp = args.project / "data/weekly"
    out = args.project / "results/monthly"
    weekly = pd.read_csv(inp / "weekly_anonymized.csv")
    allpanel = pd.read_csv(args.project / "data/selection/all_store_month_anonymized.csv")
    idmeta = pd.read_csv(args.project / "results/selection/store_selection_audit.csv")
    extras = [col for col in ["route", "zone"] if col not in allpanel.columns]
    if extras:
        allpanel = allpanel.merge(
            idmeta[["store_id"] + extras], on="store_id", validate="many_to_one"
        )
    assert not weekly.duplicated(["store_id", "week_start"]).any()
    assert not allpanel.duplicated(["store_id", "year_month"]).any()
    source = allpanel.set_index(["store_id", "year_month"]).sort_index()
    dates = pd.to_datetime(weekly.week_start)
    assert dates.dt.weekday.eq(0).all()
    allocation_checks = []
    for method in ["week_start", "uniform_7day", "lastweek_closes_may31"]:
        x = weekly[["store_id", "sales", "transactions"]].copy()
        x["year_month"] = dates.dt.strftime("%Y-%m")
        if method != "week_start":
            ndays = np.full(len(x), 7)
            if method == "lastweek_closes_may31":
                ndays[dates.eq(dates.max())] = 2
            days_first = np.minimum(
                (dates + pd.offsets.MonthEnd(0) - dates).dt.days.to_numpy() + 1, ndays
            )
            weights = days_first / ndays
            first = x.copy()
            second = x.copy()
            first[["sales", "transactions"]] = x[["sales", "transactions"]].mul(weights, axis=0)
            second[["sales", "transactions"]] = x[["sales", "transactions"]].mul(
                1 - weights, axis=0
            )
            second["year_month"] = (dates + pd.offsets.MonthBegin(1)).dt.strftime("%Y-%m")
            second = second.loc[weights < 1]
            x = pd.concat([first, second], ignore_index=True)
        rebuilt = (
            x.groupby(["store_id", "year_month"])[["sales", "transactions"]].sum().sort_index()
        )
        stored = (
            pd.read_csv(out / f"panel_{method}.csv")
            .set_index(["store_id", "year_month"])
            .sort_index()
        )
        assert rebuilt.index.equals(stored.index)
        errors = {k: float(abs(rebuilt[k] - stored[k]).max()) for k in ["sales", "transactions"]}
        for k in errors:
            assert np.allclose(rebuilt[k], stored[k], rtol=1e-12, atol=1e-6)
        if method == "week_start":
            assert rebuilt.index.equals(source.index) and len(rebuilt) == 5012
            for k in errors:
                assert np.array_equal(rebuilt[k].to_numpy(), source[k].to_numpy())
            for k in ["airport", "industry", "route", "zone"]:
                assert stored[k].equals(source[k])
        for k in errors:
            assert np.isclose(rebuilt[k].sum(), weekly[k].sum(), rtol=1e-12, atol=1e-5)
        allocation_checks.append(
            dict(
                method=method,
                rows=len(rebuilt),
                **{f"{k}_max_difference": v for k, v in errors.items()},
            )
        )
    summary = pd.read_csv(out / "monthly_feasibility_summary.csv")
    paths = pd.read_csv(out / "monthly_contract_paths.csv")
    checks = []
    for (s, g), d in paths.groupby(["scenario", "industry"]):
        r = summary[summary.scenario.eq(s) & summary.industry.eq(g)].iloc[0]
        n = d.passenger_index.to_numpy()
        x = d.sales_index.to_numpy()
        b = d.pax_burden.to_numpy()
        assert np.allclose(n / x, b, rtol=1e-10, atol=1e-12)
        c = float(r.cap)
        h = float(r.floor)
        calculated = {
            "pax_pass": int(((n >= h) & (b <= c)).sum()),
            "pax_floor_fail": int((n < h).sum()),
            "pax_burden_fail": int((b > c).sum()),
            "mixed_exists": int((c * x >= h).sum()),
            "pax_count_lower": int(((d.passenger_lower >= h) & (d.pax_burden_upper <= c)).sum()),
            "pax_count_upper": int(((d.passenger_upper >= h) & (d.pax_burden_lower <= c)).sum()),
        }
        for w, col in [(0, "fixed_w0_pass"), (0.5, "fixed_w05_pass"), (1, "fixed_w1_pass")]:
            payment = 1 - w + w * x
            calculated[col] = int(((payment >= h) & (payment <= c * x)).sum())
            assert calculated[col] <= calculated["mixed_exists"]
        for col, value in calculated.items():
            assert int(r[col]) == value
        assert bool(r.mixed_common_share_exists) == bool(c * x.min() >= h)
        assert (
            calculated["pax_count_lower"] <= calculated["pax_pass"] <= calculated["pax_count_upper"]
        )
        checks.append(dict(scenario=s, industry=g, **calculated))
    base = pd.read_csv(out / "analysis_sample_original_common.csv")
    weighted = pd.read_csv(out / "analysis_sample_weighted_common.csv")
    key = ["store_id", "year_month"]
    assert (
        len(base) == len(weighted) == 3285
        and base.store_id.nunique() == weighted.store_id.nunique() == 106
    )
    assert set(map(tuple, base[key].values)) == set(map(tuple, weighted[key].values))
    estimates = pd.read_csv(out / "monthly_estimates.csv")
    for s, dd in estimates.groupby("scenario"):
        q = len(dd[dd.outcome.eq("sales")])
        pax = dd[dd.outcome.isin(["passengers", "pax_burden"])]
        assert pax.simultaneous_family_size.eq(2 * q).all()
        crit = t.ppf(1 - 0.05 / (2 * 2 * q), pax.cluster_t_df.to_numpy())
        assert np.allclose(crit, pax.simultaneous_critical, rtol=1e-12)
        assert np.allclose(
            np.log(pax.simultaneous_lower),
            pax.coefficient - crit * pax.se_component_sum,
            atol=1e-12,
        )
        assert np.allclose(
            np.log(pax.simultaneous_upper),
            pax.coefficient + crit * pax.se_component_sum,
            atol=1e-12,
        )
        assert dd.loc[dd.nonpositive_variance, "se_two_way"].isna().all()

    alt = pd.DataFrame(fit(weighted.to_dict("records"), "weighted_common", monthly=True))
    alt["industry"] = alt.industry.map(
        {"면세점업": "Duty-free", "식음료업": "F&B", "판매업": "Retail"}
    )
    new = estimates[estimates.scenario.eq("weighted_common")]
    paired = alt.merge(
        new, on=["industry", "period", "outcome"], validate="one_to_one", suffixes=("_old", "_new")
    )
    coef_error = float(abs(paired.coefficient_old - paired.coefficient_new).max())
    se_error = float(abs(paired.se_two_way_old - paired.se_two_way_new).max())
    assert len(paired) == 522 and coef_error < 1e-9 and se_error < 1e-9

    annual = pd.read_csv(out / "annual_estimates.csv")
    families = []
    for prefix in ["original_common", "weighted_common"]:
        rows = []
        for suffix in ["", "_domestic", "_domestic_airside"]:
            for g in ["F&B", "Retail"]:
                row = (
                    annual[
                        annual.scenario.eq(prefix + suffix)
                        & annual.industry.eq(g)
                        & annual.outcome.eq("pax_burden")
                        & annual.period.astype(str).eq("2022")
                    ]
                    .iloc[0]
                    .to_dict()
                )
                row["p_recomputed"] = float(
                    2 * t.sf(abs(row["coefficient"] / row["se_two_way"]), row["cluster_t_df"])
                )
                rows.append(row)
        family = pd.DataFrame(rows)
        family["p_holm_six"] = holm(family.p_recomputed.to_numpy())
        family["comparison_family"] = prefix + " six reported Table 5-like comparisons"
        families.append(family)
    pd.concat(families).to_csv(
        args.out / "calendar_alignment_holm_six.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(allocation_checks).to_csv(
        args.out / "independent_allocation_checks.csv", index=False
    )
    pd.DataFrame(checks).to_csv(args.out / "independent_monthly_counts.csv", index=False)
    report = {
        "status": "passed",
        "all_5012_original_ID_months_reconcile_exactly": True,
        "metadata_mapping_matches_all_original_months": True,
        "alternate_allocation_algorithm_matches": True,
        "same_common_support_3285_106": True,
        "all_contract_counts_independently_recomputed": True,
        "common_share_intersection_condition_checked": True,
        "joint_passenger_burden_family_size_correct": True,
        "nonpositive_variances_not_silently_regularized": True,
        "independent_weighted_fit_rows": len(paired),
        "independent_coefficient_max_difference": coef_error,
        "independent_standard_error_max_difference": se_error,
        "inference_scope": "Approximate component-sum CR1/Bonferroni sensitivity, not finite-sample confidence theorem or future probability",
    }
    (args.out / "independent_monthly_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

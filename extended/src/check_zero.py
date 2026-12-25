import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--zero-output", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    package = args.project
    d = pd.read_csv(package / "data/selection/all_store_month_anonymized.csv")
    a = pd.read_csv(package / "results/selection/store_selection_audit.csv")
    assert not d.duplicated(["store_id", "year_month"]).any()
    assert not a.duplicated("store_id").any()
    assert d.groupby("store_id").industry.nunique().eq(1).all()
    assert (
        d.groupby("store_id").industry.first().sort_index()
        == a.set_index("store_id").industry.sort_index()
    ).all()
    r = set(a.loc[a.status.eq("retained"), "store_id"])
    p = set(d.loc[d.year_month.eq("2019-12") & d.sales.gt(0) & d.transactions.gt(0), "store_id"])
    assert len(r) == 113 and len(p) == 115 and len(r & p) == 110
    B = d[d.year_month.lt("2020-01")].groupby("store_id").sales.mean()
    assert B.reindex(sorted(r | p)).gt(0).all()
    months = pd.period_range("2020-01", "2022-05", freq="M").astype(str)
    original = d.set_index(["store_id", "year_month"]).sales
    groups = a.set_index("store_id").industry
    last = d.groupby("store_id").year_month.max()
    checks = []
    for cname, ids in [("retained_113", r), ("dec2019_positive_115", p)]:
        for g in sorted(groups.reindex(sorted(ids)).unique()):
            gi = sorted(i for i in ids if groups[i] == g)
            M = pd.DataFrame(index=months, columns=gi, dtype=float)
            for i in gi:
                s = d[d.store_id.eq(i)].set_index("year_month").sales
                M[i] = s.reindex(months)
            observed = M.notna()
            terminal = pd.DataFrame({i: (M[i].isna() & (M.index > last[i])) for i in gi})
            numerator = M.sum(axis=1)
            ref = B.reindex(gi)
            den_obs = observed.mul(ref, axis=1).sum(axis=1)
            den_terminal = terminal.mul(ref, axis=1).sum(axis=1)
            den_full = float(ref.sum())
            result = pd.DataFrame(
                {
                    "observed_support_ratio": numerator / den_obs,
                    "terminal_zero_evaluable_support_ratio": numerator / (den_obs + den_terminal),
                    "all_missing_zero_fixed_cohort_ratio": numerator / den_full,
                }
            )
            stored = pd.read_csv(args.zero_output / "monthly_zero_sales_scenarios.csv")
            stored = stored[stored.cohort.eq(cname) & stored.industry.eq(g)].set_index("period")
            error = max(float(abs(result[col] - stored[col]).max()) for col in result.columns)
            assert error < 1e-12
            sel = M.loc[M.index.str.startswith("2022")]
            snum = float(sel.sum().sum())
            sobs = float(den_obs.loc[sel.index].sum())
            sterm = float(den_terminal.loc[sel.index].sum())
            sfull = len(sel) * den_full
            ratios = {
                "observed_support_ratio": snum / sobs,
                "terminal_zero_evaluable_support_ratio": snum / (sobs + sterm),
                "all_missing_zero_fixed_cohort_ratio": snum / sfull,
            }
            ps = pd.read_csv(args.zero_output / "period_zero_sales_scenarios.csv")
            row = ps[ps.cohort.eq(cname) & ps.industry.eq(g) & ps.period.eq("2022_Jan_May")].iloc[0]
            perror = max(abs(v - float(row[k])) for k, v in ratios.items())
            assert perror < 1e-12
            checks.append(
                dict(
                    cohort=cname,
                    industry=g,
                    n_ids=len(gi),
                    monthly_max_abs_diff=error,
                    period_max_abs_diff=perror,
                    terminal_missing_cells=int(terminal.sum().sum()),
                    other_missing_cells=int((M.isna() & ~terminal).sum().sum()),
                    observed_negative_cells=int(M.lt(0).sum().sum()),
                    **ratios,
                )
            )
    grid = pd.read_csv(args.zero_output / "scenario_id_month_grid.csv")
    assert not grid.duplicated(["cohort", "store_id", "year_month"]).any()
    obs = grid[grid.observed]
    for col in [
        "sales",
        "sales_all_missing_zero",
        "sales_terminal_zero_only",
        "sales_terminal_zero_other_reference",
    ]:
        expected = original.reindex(
            pd.MultiIndex.from_frame(obs[["store_id", "year_month"]])
        ).to_numpy()
        assert np.array_equal(obs[col].to_numpy(), expected)
    for _, row in pd.read_csv(args.zero_output / "input_manifest.csv").iterrows():
        assert (
            hashlib.sha256((args.project / row.relative_path).read_bytes()).hexdigest()
            == row.sha256
        )
    pd.DataFrame(checks).to_csv(
        args.out / "independent_zero_verification.csv", index=False, encoding="utf-8-sig"
    )
    report = {
        "status": "passed",
        "source_id_month_keys_unique": True,
        "cohort_rows_unique": True,
        "source_industry_mapping_matches": True,
        "source_bytes_match_manifest": True,
        "all_observed_values_preserved_exactly": True,
        "observed_negative_values_not_clipped": True,
        "period_ratios_independently_reconstructed_from_sums": True,
        "maximum_monthly_ratio_difference": max(x["monthly_max_abs_diff"] for x in checks),
        "maximum_period_ratio_difference": max(x["period_max_abs_diff"] for x in checks),
        "interpretation": "Same observed numerator; different reference support. Full-cohort lower interpretation assumes all unobserved nets nonnegative; not same estimand as FE.",
    }
    (args.out / "independent_zero_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(pd.DataFrame(checks).to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

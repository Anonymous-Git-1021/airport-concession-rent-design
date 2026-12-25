from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

INDUSTRIES = ["면세점업", "식음료업", "판매업"]
LABELS = dict(zip(INDUSTRIES, ["Duty-free", "F&B", "Retail"]))
PERIODS = pd.period_range("2020-01", "2022-05", freq="M").astype(str).tolist()
CAP, FLOOR = 1.5, 0.8


def save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.15g")


def ratio(num: float, den: float) -> float:
    return num / den if den > 0 else np.nan


def summarize(rows: pd.DataFrame, cohort: str, industry: str, period: str) -> dict:
    observed = rows["observed"]
    terminal = rows["terminal_missing"]
    other = rows["other_missing"]
    s = float(rows.loc[observed, "sales"].sum())
    b_obs = float(rows.loc[observed, "baseline_monthly_sales"].sum())
    b_terminal = float(rows.loc[terminal, "baseline_monthly_sales"].sum())
    b_other = float(rows.loc[other, "baseline_monthly_sales"].sum())
    b_full = float(rows["baseline_monthly_sales"].sum())
    pos = observed & rows["sales"].gt(0)
    zero = observed & rows["sales"].eq(0)
    neg = observed & rows["sales"].lt(0)
    obs_nonnegative = pos | zero
    positive_feasible = pos & rows["observed_sales_ratio"].ge(FLOOR / CAP)

    full_nonnegative_n = int((~neg).sum())
    out = dict(
        cohort=cohort,
        industry=industry,
        industry_label=LABELS[industry],
        period=period,
        n_ids=rows.store_id.nunique(),
        n_months=rows.year_month.nunique(),
        potential_id_months=len(rows),
        observed_id_months=int(observed.sum()),
        observed_positive_sales_id_months=int(pos.sum()),
        observed_zero_sales_id_months=int(zero.sum()),
        observed_negative_sales_id_months=int(neg.sum()),
        terminal_missing_id_months=int(terminal.sum()),
        other_missing_id_months=int(other.sum()),
        all_missing_id_months=int((~observed).sum()),
        observed_net_sales_sum=s,
        observed_reference_sum=b_obs,
        terminal_reference_sum=b_terminal,
        other_missing_reference_sum=b_other,
        full_cohort_reference_sum=b_full,
        observed_reference_coverage=ratio(b_obs, b_full),
        terminal_reference_share=ratio(b_terminal, b_full),
        other_missing_reference_share=ratio(b_other, b_full),
        observed_support_ratio=ratio(s, b_obs),
        terminal_zero_evaluable_support_ratio=ratio(s, b_obs + b_terminal),
        all_missing_zero_fixed_cohort_ratio=ratio(s, b_full),
        terminal_zero_other_reference_fixed_cohort_ratio=ratio(s + b_other, b_full),
        observed_nonnegative_eligible_id_months=int(obs_nonnegative.sum()),
        observed_feasible_id_months=int(positive_feasible.sum()),
        observed_feasible_share=ratio(int(positive_feasible.sum()), int(obs_nonnegative.sum())),
        all_missing_zero_nonnegative_eligible_id_months=full_nonnegative_n,
        all_missing_zero_feasible_id_months=int(positive_feasible.sum()),
        all_missing_zero_feasible_share=ratio(int(positive_feasible.sum()), full_nonnegative_n),
    )
    assert out["potential_id_months"] == out["observed_id_months"] + out["all_missing_id_months"]
    assert np.isclose(b_full, b_obs + b_terminal + b_other, rtol=1e-12)

    if b_obs > 0:
        assert np.isclose(
            out["all_missing_zero_fixed_cohort_ratio"],
            out["observed_support_ratio"] * out["observed_reference_coverage"],
            rtol=1e-12,
            atol=1e-14,
        )
    return out


def main(root: Path, output: Path) -> None:
    package = root
    panel_path = package / "data/selection" / "all_store_month_anonymized.csv"
    audit_path = package / "results/selection" / "store_selection_audit.csv"
    history_path = package / "results/selection" / "baseline_only_record_history.csv"
    inputs = [panel_path, audit_path, history_path]
    initial_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    data = pd.read_csv(panel_path)
    audit = pd.read_csv(audit_path)
    history = pd.read_csv(history_path)
    assert len(data) == 5012 and data.store_id.nunique() == 248
    assert not data.duplicated(["store_id", "year_month"]).any()
    assert np.isfinite(data.sales).all()
    assert data.year_month.between("2018-01", "2022-05").all()
    positive = data.sales.gt(0) & data.transactions.gt(0)
    retained = set(audit.loc[audit.status.eq("retained"), "store_id"])
    dec2019 = set(data.loc[data.year_month.eq("2019-12") & positive, "store_id"])
    assert len(retained) == 113 and len(dec2019) == 115
    cohorts = {"retained_113": retained, "dec2019_positive_115": dec2019}
    base = (
        data[data.year.lt(2020)]
        .groupby("store_id")
        .agg(
            baseline_monthly_sales=("sales", "mean"),
            baseline_observed_months=("year_month", "size"),
            baseline_observed_negative_months=("sales", lambda x: int(x.lt(0).sum())),
            baseline_observed_zero_months=("sales", lambda x: int(x.eq(0).sum())),
        )
        .reset_index()
    )
    meta = audit[
        [
            "store_id",
            "industry",
            "airport",
            "status",
            "first_record",
            "last_record",
            "lease_end_max",
        ]
    ]
    base = meta.merge(base, on="store_id", how="left", validate="one_to_one")
    base = base[base.store_id.isin(retained | dec2019)].copy()
    assert base.baseline_monthly_sales.gt(0).all()
    base["in_retained_113"] = base.store_id.isin(retained)
    base["in_dec2019_positive_115"] = base.store_id.isin(dec2019)
    save(base, output / "baseline_references_and_cohort_members.csv")
    post = data[data.year.ge(2020)][["store_id", "year_month", "sales", "transactions"]].copy()
    grids, monthly, period, cohort_audit = [], [], [], []
    period_sets = {
        "2020": [m for m in PERIODS if m.startswith("2020")],
        "2021": [m for m in PERIODS if m.startswith("2021")],
        "2022_Jan_May": [m for m in PERIODS if m.startswith("2022")],
        "2020_2022May": PERIODS,
    }
    for label, ids in cohorts.items():
        grid = pd.MultiIndex.from_product(
            [sorted(ids), PERIODS], names=["store_id", "year_month"]
        ).to_frame(index=False)
        grid = grid.merge(base, on="store_id", how="left", validate="many_to_one")
        grid = grid.merge(
            post, on=["store_id", "year_month"], how="left", validate="one_to_one", indicator=True
        )
        grid["observed"] = grid.pop("_merge").eq("both")
        grid["terminal_missing"] = ~grid.observed & grid.year_month.gt(grid.last_record)
        grid["other_missing"] = ~grid.observed & ~grid.terminal_missing
        grid["observed_sales_ratio"] = grid.sales / grid.baseline_monthly_sales
        grid["sales_all_missing_zero"] = grid.sales.where(grid.observed, 0.0)
        grid["sales_terminal_zero_only"] = grid.sales.where(~grid.terminal_missing, 0.0)
        grid["sales_terminal_zero_other_reference"] = (
            grid.sales_all_missing_zero + grid.baseline_monthly_sales.where(grid.other_missing, 0.0)
        )
        grid["cohort"] = label
        grid["cell_status"] = np.select(
            [grid.terminal_missing, grid.other_missing, grid.sales.lt(0), grid.sales.eq(0)],
            [
                "terminal_missing",
                "other_missing",
                "observed_negative_net_sales",
                "observed_zero_net_sales",
            ],
            default="observed_positive_net_sales",
        )
        assert grid.sales_all_missing_zero.notna().all()
        assert grid.loc[grid.observed, "sales_all_missing_zero"].equals(
            grid.loc[grid.observed, "sales"]
        )
        assert np.isclose(grid.sales_all_missing_zero.sum(), grid.loc[grid.observed, "sales"].sum())
        for industry in INDUSTRIES:
            group = grid[grid.industry.eq(industry)]
            for month, sub in group.groupby("year_month"):
                monthly.append(summarize(sub, label, industry, month))
            for pname, months in period_sets.items():
                period.append(
                    summarize(group[group.year_month.isin(months)], label, industry, pname)
                )
            terminal_ids = group.loc[group.terminal_missing, "store_id"].nunique()
            members = base[base.store_id.isin(ids) & base.industry.eq(industry)]
            cohort_audit.append(
                dict(
                    cohort=label,
                    industry=industry,
                    industry_label=LABELS[industry],
                    n_ids=members.store_id.nunique(),
                    n_terminal_missing_ids=terminal_ids,
                    n_ids_no_post_record=int(members.last_record.lt("2020-01").sum()),
                    n_ids_with_nonterminal_gaps=group.loc[
                        group.other_missing, "store_id"
                    ].nunique(),
                    terminal_missing_id_months=int(group.terminal_missing.sum()),
                    other_missing_id_months=int(group.other_missing.sum()),
                    observed_negative_sales_id_months=int(
                        (group.observed & group.sales.lt(0)).sum()
                    ),
                    baseline_months_min=int(members.baseline_observed_months.min()),
                    baseline_months_median=float(members.baseline_observed_months.median()),
                    baseline_months_max=int(members.baseline_observed_months.max()),
                    monthly_reference_sales_sum=float(members.baseline_monthly_sales.sum()),
                )
            )
        grids.append(grid)
    monthly = pd.DataFrame(monthly)
    period = pd.DataFrame(period)
    cohort_audit = pd.DataFrame(cohort_audit)
    grid = pd.concat(grids, ignore_index=True)
    assert cohort_audit.query("cohort=='retained_113'").n_terminal_missing_ids.sum() == 70
    assert cohort_audit.query("cohort=='retained_113'").terminal_missing_id_months.sum() == 1391
    assert cohort_audit.query("cohort=='retained_113'").other_missing_id_months.sum() == 151

    mfull = monthly.groupby(["cohort", "industry"]).full_cohort_reference_sum.agg(["min", "max"])
    assert np.allclose(mfull["min"], mfull["max"], rtol=1e-12)
    assert (monthly.all_missing_zero_fixed_cohort_ratio > 0).all()
    save(monthly, output / "monthly_zero_sales_scenarios.csv")
    save(period, output / "period_zero_sales_scenarios.csv")
    key_columns = [
        "cohort",
        "industry_label",
        "observed_support_ratio",
        "terminal_zero_evaluable_support_ratio",
        "all_missing_zero_fixed_cohort_ratio",
        "observed_reference_coverage",
    ]
    save(period.loc[period.period.eq("2022_Jan_May"), key_columns], output / "key_2022_results.csv")
    save(cohort_audit, output / "cohort_and_missingness_audit.csv")
    save(grid, output / "scenario_id_month_grid.csv")
    terminal = grid[grid.terminal_missing]
    save(
        terminal[
            [
                "cohort",
                "store_id",
                "industry",
                "year_month",
                "last_record",
                "baseline_monthly_sales",
                "sales_all_missing_zero",
            ]
        ],
        output / "terminal_zero_cells.csv",
    )
    leftovers = history[~history.recorded_expiry_before2020].copy()
    assert len(history) == 64 and len(leftovers) == 14 and leftovers.last_record.lt("2020-01").all()
    save(leftovers, output / "baseline_only_14_identity_audit.csv")
    definitions = [
        (
            "observed_support_ratio",
            "Observed sales divided by baseline B_i summed only over IDs with an observed row in the evaluated month; changing support; pooled period ratio uses sums of numerator and denominator across months.",
        ),
        (
            "terminal_zero_evaluable_support_ratio",
            "Observed sales divided by B_i for observed rows plus terminal missing rows assigned zero. Other missing rows remain excluded. This is NOT a fixed-full-cohort lower bound.",
        ),
        (
            "all_missing_zero_fixed_cohort_ratio",
            "Observed sales plus zero for ALL missing rows divided by the full fixed-cohort B_i sum. Conditional lower bound only if unobserved net sales in every declared missing cell are nonnegative.",
        ),
        (
            "terminal_zero_other_reference_fixed_cohort_ratio",
            "Terminal gaps assigned zero, other gaps assigned B_i, full-cohort denominator. Explicit sensitivity assumption; not a bound.",
        ),
        (
            "baseline_monthly_sales",
            "B_i: arithmetic mean of all observed monthly net sales in2018--2019, including any observed zero/negative records. All selected B_i are positive. No seasonal adjustment; no artificial baseline for missing months.",
        ),
        (
            "terminal_missing",
            "No observed row and calendar month later than ID's last recorded month, using any recorded value, not only positive values. Does not identify closure.",
        ),
        (
            "other_missing",
            "A missing row on or before ID's last recorded month, including pre-first-post and intermittent gaps.",
        ),
        (
            "individual_feasible_counts",
            "Conditional level-constraint checks with c=1.5,h=0.8,R_i>0 and rho_i=R_i/B_i. Positive observed rows pass iff S_i/B_i >=h/c. Observed/hypothetical zeros fail h>0. Negative net-sales rows are preserved in sums and excluded from the nonnegative-sales feasibility domain. Counts do not establish tenant profitability or actual contract effects.",
        ),
        (
            "period_aggregation",
            "For a multi-month period, sum monthly sales and corresponding reference exposures before division. This is a ratio of sums, not an unweighted mean of monthly changing-support ratios.",
        ),
    ]
    save(pd.DataFrame(definitions, columns=["field", "definition"]), output / "definitions.csv")
    manifest = []
    for path in inputs:
        final_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        assert final_hash == initial_hashes[path], f"Source changed during execution: {path}"
        manifest.append(
            dict(
                relative_path=str(path.relative_to(root)),
                sha256=final_hash,
                size_bytes=path.stat().st_size,
                before_after_hash_equal=True,
            )
        )
    save(pd.DataFrame(manifest), output / "input_manifest.csv")
    report = dict(
        status="completed",
        source_rows=len(data),
        source_ids=data.store_id.nunique(),
        source_files_unchanged=True,
        baseline="Mean of all observed2018--2019 monthly net sales, one positive reference per selected administrative ID",
        stress_window="2020-01 through2022-05;29 calendar months",
        scenarios_evaluated=list(dict(definitions))[:4],
        zero_scenario_assumption="Unobserved net sales are set to zero; observed negative values retained. Lower-bound interpretation conditional on nonnegative unobserved net sales.",
        caveats=[
            "Administrative histories may split through renewal or coding; no physical closure identification.",
            "Current113 cohort conditions on positive pre/post activity; Dec2019 cohort is chosen only with pre2020 observed activity.",
            "All-missing-zero is a hypothetical stress path, not estimated missing data or an attrition-corrected causal estimate.",
            "Fixed-cohort level ratios differ from FE geometric indices and from recorded rent-weighted airport revenue.",
            "No standard errors or significance claims are attached to these deterministic scenario comparisons.",
            "Baseline means use unequal observed histories; period results are not seasonally adjusted.",
            "No replacement ID is inferred; cohort counts do not trace continuity of physical premises.",
        ],
        validation={
            "all_aggregate_monthly_scenario_sales_positive": True,
            "observed_values_preserved": True,
            "fixed_denominators_verified": True,
            "denominator_coverage_identity_verified": True,
            "retained_terminal_ids": 70,
            "retained_terminal_cells": 1391,
            "retained_other_missing_cells": 151,
            "baseline_only_14_all_end_before2020": True,
        },
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
    )
    (output / "analysis_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(cohort_audit.to_string(index=False))
    cols = [
        "cohort",
        "industry_label",
        "period",
        "observed_support_ratio",
        "terminal_zero_evaluable_support_ratio",
        "all_missing_zero_fixed_cohort_ratio",
        "terminal_zero_other_reference_fixed_cohort_ratio",
        "observed_reference_coverage",
    ]
    print(period[period.period.eq("2022_Jan_May")][cols].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main(args.input_root.resolve(), args.output_dir.resolve())

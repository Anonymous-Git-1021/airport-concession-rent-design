from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

FAMILY = [
    ("matched_positive", "식음료업"),
    ("matched_positive", "판매업"),
    ("domestic_only", "식음료업"),
    ("domestic_only", "판매업"),
    ("domestic_airside", "식음료업"),
    ("domestic_airside", "판매업"),
]
LABELS = {
    "matched_positive": "All matched",
    "domestic_only": "Domestic",
    "domestic_airside": "Domestic airside",
    "식음료업": "F&B",
    "판매업": "Retail",
}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("One-dimensional p-value array required")
    result = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if valid.size:
        if ((p[valid] < 0) | (p[valid] > 1)).any():
            raise ValueError("p-values must be in [0,1]")
        order = valid[np.argsort(p[valid], kind="stable")]
        adjusted = np.maximum.accumulate((p.size - np.arange(valid.size)) * p[order])
        result[order] = np.minimum(1.0, adjusted)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input)
    records = []
    for sample, industry in FAMILY:
        selected = data.loc[
            data["sample"].eq(sample)
            & data.industry.eq(industry)
            & data.period.astype(str).eq("2022")
            & data.outcome.eq("pax_burden")
        ]
        if len(selected) != 1:
            raise ValueError(
                f"Expected one coefficient for {sample}, {industry}; got {len(selected)}"
            )
        row = selected.iloc[0]
        beta = float(row.coefficient)
        se = float(row.se_two_way)
        df = int(row.cluster_t_df)
        variance_flag = str(row.negative_variance_flag).lower() == "true"
        if variance_flag or not (np.isfinite(se) and se > 0 and df > 0):
            raise ValueError("Invalid marginal inference: do not silently shrink the family")
        raw_p = float(2 * t.sf(abs(beta / se), df))
        crit = float(t.ppf(0.975, df))
        records.append(
            dict(
                sample=sample,
                sample_label=LABELS[sample],
                industry=industry,
                industry_label=LABELS[industry],
                period="2022 Jan-May",
                null_hypothesis="burden index = 1; two-sided",
                coefficient=beta,
                se_two_way=se,
                cluster_t_df=df,
                burden_index=float(np.exp(beta)),
                pointwise_ci95_lower=float(np.exp(beta - crit * se)),
                pointwise_ci95_upper=float(np.exp(beta + crit * se)),
                p_unadjusted=raw_p,
                source_p=float(row.p_t),
                n_observations=int(row.n_obs),
                n_ids_total=int(row.n_stores_total),
                n_ids_category=int(row.n_stores_category),
            )
        )
    result = pd.DataFrame(records)
    result["p_holm_six"] = holm(result.p_unadjusted.to_numpy())
    result["reject_unadjusted_5pct"] = result.p_unadjusted < 0.05
    result["reject_holm_5pct"] = result.p_holm_six < 0.05
    result["family_size"] = len(FAMILY)
    result["family_scope"] = "Table 5 six reported 2022 burden comparisons; overlapping samples"
    result["ci_scope"] = "Pointwise 95%; not Holm-adjusted confidence intervals"
    result.to_csv(args.out / "holm_six_comparisons.csv", index=False, encoding="utf-8-sig")
    summary = dict(
        input_name=args.input.name,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        input_rows=len(data),
        tests=len(result),
        raw_p_reproduction_max_abs_diff=float(abs(result.p_unadjusted - result.source_p).max()),
        rejected_unadjusted_5pct=int(result.reject_unadjusted_5pct.sum()),
        rejected_holm_5pct=int(result.reject_holm_5pct.sum()),
        method="Holm step-down; two-sided t probabilities with stored full-design CR1 standard errors and df",
        limitation="Adjusts the six reported comparisons only; does not repair sparse marginal inference or selection",
    )
    (args.out / "holm_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        result[
            ["sample_label", "industry_label", "burden_index", "p_unadjusted", "p_holm_six"]
        ].to_string(index=False)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

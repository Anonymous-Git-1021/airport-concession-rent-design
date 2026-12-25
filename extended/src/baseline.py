from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

MAIN_INDUSTRIES = ["면세점업", "식음료업", "판매업"]
POST_YEARS = [2020, 2021, 2022]


def _demean_by_group(matrix: np.ndarray, codes: np.ndarray) -> np.ndarray:
    out = matrix.copy()
    df = pd.DataFrame(out)
    df["_g"] = codes
    means = df.groupby("_g").transform("mean").iloc[:, : matrix.shape[1]].to_numpy()
    return out - means


def residualize_two_way(
    matrix: np.ndarray, group1: pd.Series, group2: pd.Series, tol: float = 1e-10
) -> np.ndarray:
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    res = mat - mat.mean(axis=0, keepdims=True)
    codes1 = pd.Categorical(group1).codes
    codes2 = pd.Categorical(group2).codes
    for _ in range(100):
        old = res.copy()
        res = _demean_by_group(res, codes1)
        res = _demean_by_group(res, codes2)
        if np.max(np.abs(res - old)) < tol:
            break
    return res


def normal_p_value(z: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda x: math.erfc(abs(float(x)) / math.sqrt(2.0)))(z)


def fit_fwl_ols(
    y: pd.Series,
    D: pd.DataFrame,
    store_fe: pd.Series,
    month_fe: pd.Series,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    y_res = residualize_two_way(y.to_numpy(), store_fe, month_fe).reshape(-1)
    X_res = residualize_two_way(D.to_numpy(), store_fe, month_fe)

    coef = np.linalg.lstsq(X_res, y_res, rcond=None)[0]
    fitted = X_res @ coef
    resid = y_res - fitted
    n, k = X_res.shape
    xtx_inv = np.linalg.pinv(X_res.T @ X_res)
    meat = X_res.T @ ((resid**2)[:, None] * X_res)
    cov_hc1 = (n / max(n - k, 1)) * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc1), 0))
    z = coef / se
    pvals = normal_p_value(z)
    return (
        pd.Series(coef, index=D.columns),
        pd.Series(se, index=D.columns),
        pd.Series(pvals, index=D.columns),
    )


def estimate_shock_indices(reg: pd.DataFrame, shock_type: str = "year") -> pd.DataFrame:
    if shock_type not in {"year", "month"}:
        raise ValueError("shock_type must be 'year' or 'month'.")

    reg = reg.copy()
    if shock_type == "year":
        reg["shock_key"] = np.where(
            reg["year"].isin(POST_YEARS),
            reg["industry"] + "_" + reg["year"].astype(str),
            "baseline",
        )
        shock_levels = [f"{g}_{y}" for g in MAIN_INDUSTRIES for y in POST_YEARS]
        shock_col = "shock_key"

        def parse(key: str) -> Tuple[str, int, str | None, int | None]:
            industry, year = key.rsplit("_", 1)
            return industry, int(year), None, None

    else:
        post_months = sorted(reg.loc[reg["year"].isin(POST_YEARS), "year_month"].unique())
        reg["shock_mkey"] = np.where(
            reg["year"].isin(POST_YEARS),
            reg["industry"] + "_" + reg["year_month"],
            "baseline",
        )
        shock_levels = [f"{g}_{ym}" for g in MAIN_INDUSTRIES for ym in post_months]
        shock_col = "shock_mkey"

        def parse(key: str) -> Tuple[str, int, str, int]:
            industry, ym = key.rsplit("_", 1)
            return industry, int(ym[:4]), ym, int(ym[-2:])

    D = pd.get_dummies(reg[shock_col], dtype=float).reindex(columns=shock_levels, fill_value=0.0)
    outcomes = {
        "sales": "ln_sales",
        "transactions": "ln_transactions",
        "avg_ticket": "ln_avg_ticket",
    }
    results = {}
    for label, ycol in outcomes.items():
        results[label] = fit_fwl_ols(reg[ycol], D, reg["store_id"], reg["month"])

    rows = []
    for key in shock_levels:
        industry, year, ym, month = parse(key)
        row = {"industry": industry, "year": year}
        if shock_type == "month":
            row["ym"] = ym
            row["month"] = month
        for label in outcomes:
            coef, se, pval = results[label]
            row[f"coef_{label}"] = float(coef[key])
            row[f"se_{label}"] = float(se[key])
            row[f"p_{label}"] = float(pval[key])
            row[f"idx_{label}"] = float(np.exp(coef[key]))
        row["decomp_error"] = row["coef_sales"] - row["coef_transactions"] - row["coef_avg_ticket"]
        rows.append(row)

    out = pd.DataFrame(rows)
    if shock_type == "year":
        return out[
            [
                "industry",
                "year",
                "coef_sales",
                "se_sales",
                "p_sales",
                "idx_sales",
                "coef_transactions",
                "se_transactions",
                "p_transactions",
                "idx_transactions",
                "coef_avg_ticket",
                "se_avg_ticket",
                "p_avg_ticket",
                "idx_avg_ticket",
                "decomp_error",
            ]
        ]
    return out[
        [
            "industry",
            "ym",
            "year",
            "month",
            "idx_sales",
            "idx_transactions",
            "idx_avg_ticket",
            "coef_sales",
            "coef_transactions",
            "coef_avg_ticket",
            "decomp_error",
        ]
    ]


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    reg = pd.read_csv(data / "panel/regression_sample.csv")
    for y in ["sales", "transactions", "avg_ticket"]:
        reg[f"ln_{y}"] = np.log(reg[y])
    for kind, name in [
        ("year", "original_year_estimates"),
        ("month", "original_monthly_hdfe_stress_indices"),
    ]:
        estimate_shock_indices(reg, kind).to_csv(
            data / "indices" / f"{name}.csv", index=False, encoding="utf-8-sig"
        )

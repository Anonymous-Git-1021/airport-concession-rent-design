import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def interval(x, c, h):
    if x >= 1:
        return 0.0, 1.0, True
    lo = max(0.0, (1 - c * x) / (1 - x))
    hi = min(1.0, (1 - h) / (1 - x))
    return lo, hi, bool(c * x >= h)


def diagnostic(x, eps):
    return (1 / np.maximum(np.asarray(x, float), eps) - 1) ** 2


def evaluate(
    df,
    sample_col="sample",
    group_col="industry",
    value_col="index",
    lower_col="bonf_lower",
    upper_col="bonf_upper",
):
    rows = []
    grid = []
    diag = []
    for (sample, g), s in df.groupby([sample_col, group_col], sort=False):
        x = s[value_col].to_numpy(float)
        lo = s[lower_col].to_numpy(float)
        hi = s[upper_col].to_numpy(float)
        if not (np.all(lo > 0) and np.all(lo <= x) and np.all(x <= hi)):
            raise ValueError("Invalid positive uncertainty rectangle")
        x0 = x.min()
        xl = lo.min()
        xu = hi.min()
        for c, h in [(1.5, 0.8), (2, 0.8), (3, 0.8), (2, 0.5), (3, 0.5)]:
            wl, wu, ok = interval(x0, c, h)
            il, iu, iok = interval(xl, c, h)
            ol, ou, ook = interval(xu, c, h)
            rows.append(
                dict(
                    sample=sample,
                    industry=g,
                    c=c,
                    h=h,
                    months=len(x),
                    min_point=x0,
                    min_lower=xl,
                    min_upper=xu,
                    K_point=int(np.sum(c * x >= h)),
                    K_lower=int(np.sum(c * lo >= h)),
                    K_upper=int(np.sum(c * hi >= h)),
                    hmax_point=min(1.0, c * x0),
                    hmax_lower=min(1.0, c * xl),
                    hmax_upper=min(1.0, c * xu),
                    cmin_point=max(1.0, h / x0),
                    cmin_lower=max(1.0, h / xu),
                    cmin_upper=max(1.0, h / xl),
                    point_feasible=ok,
                    point_w_lower=wl,
                    point_w_upper=wu,
                    inner_nonempty=iok,
                    inner_w_lower=il,
                    inner_w_upper=iu,
                    outer_nonempty=ook,
                    outer_w_lower=ol,
                    outer_w_upper=ou,
                    classification="feasible_under_entire_rectangle"
                    if iok
                    else (
                        "infeasible_under_entire_rectangle"
                        if not ook
                        else "unresolved_under_rectangle"
                    ),
                )
            )
        for c in np.round(np.arange(1, 3.001, 0.05), 2):
            for h in np.round(np.arange(0, 1.001, 0.02), 2):
                grid.append(
                    dict(
                        sample=sample,
                        industry=g,
                        c=c,
                        h=h,
                        K_point=int(np.sum(c * x >= h)),
                        K_lower=int(np.sum(c * lo >= h)),
                        K_upper=int(np.sum(c * hi >= h)),
                        allmonth_point=bool(c * x0 >= h),
                        inner_nonempty=bool(c * xl >= h),
                        outer_nonempty=bool(c * xu >= h),
                    )
                )
        for eps in [0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3]:
            dl = diagnostic(lo, eps)
            du = diagnostic(hi, eps)
            bottom = np.minimum(dl, du)
            bottom[(lo <= 1) & (hi >= 1)] = 0
            diag.append(
                dict(
                    sample=sample,
                    industry=g,
                    epsilon=eps,
                    J_point=diagnostic(x, eps).mean(),
                    J_lower=bottom.mean(),
                    J_upper=np.maximum(dl, du).mean(),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(grid), pd.DataFrame(diag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--lower-col", default="bonf_lower")
    p.add_argument("--upper-col", default="bonf_upper")
    p.add_argument("--value-col", default="index")
    a = p.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    x = pd.read_csv(a.input)
    out = evaluate(x, lower_col=a.lower_col, upper_col=a.upper_col, value_col=a.value_col)
    for d, name in zip(
        out,
        [
            "feasibility_uncertainty_selected.csv",
            "feasibility_uncertainty_grid.csv",
            "diagnostic_uncertainty.csv",
        ],
    ):
        d.to_csv(a.outdir / name, index=False, encoding="utf-8-sig")
    print(out[0].to_string(index=False))

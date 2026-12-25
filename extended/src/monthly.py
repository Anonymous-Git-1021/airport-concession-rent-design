from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, stats

GROUPS = ["면세점업", "식음료업", "판매업"]
EN = dict(zip(GROUPS, ["Duty-free", "F&B", "Retail"]))
OUTCOMES = ["sales", "transactions", "ticket", "passengers", "intensity", "pax_burden"]
CHECKS = []


def save(d, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(d).to_csv(p, index=False, encoding="utf-8-sig")


def check(label, value, passed):
    CHECKS.append(dict(check=label, value=value, passed=bool(passed)))
    if not passed:
        raise AssertionError((label, value))


def code(v):
    return pd.factorize(pd.Series(v), sort=True)[0]


def prepost(d):
    good = set(d.loc[d.year < 2020, "store_id"]) & set(d.loc[d.year >= 2020, "store_id"])
    return d[d.store_id.isin(good)].copy()


def allocate(weekly, method):
    w = weekly.copy()
    w["week_start"] = pd.to_datetime(w.week_start)
    if method == "week_start":
        w["year_month"] = w.week_start.dt.strftime("%Y-%m")
        a = w
    else:
        pieces = []
        last = w.week_start.max()
        for day in range(7):
            a = w.copy()
            a["date"] = a.week_start + pd.Timedelta(days=day)
            ndays = np.where((a.week_start == last) & (method == "lastweek_closes_may31"), 2.0, 7.0)
            valid = day < ndays
            a = a.loc[valid].copy()
            ndays = ndays[valid]
            a["year_month"] = a.date.dt.strftime("%Y-%m")
            a["sales"] = a.sales.to_numpy() / ndays
            a["transactions"] = a.transactions.to_numpy() / ndays
            pieces.append(a)
        a = pd.concat(pieces, ignore_index=True)
    p = a.groupby(["store_id", "year_month"], as_index=False).agg(
        airport=("airport", "first"),
        industry=("industry", "first"),
        route=("route", "first"),
        zone=("zone", "first"),
        sales=("sales", "sum"),
        transactions=("transactions", "sum"),
    )
    for col in ["sales", "transactions"]:
        delta = float(p[col].sum() - weekly[col].sum())
        check(
            f"{method}_{col}_total_conservation",
            delta,
            abs(delta) <= max(1e-6, abs(float(weekly[col].sum())) * 1e-12),
        )
    p["year"] = p.year_month.str[:4].astype(int)
    p["month"] = p.year_month.str[5:7].astype(int)
    return p


def match(p, traffic):
    d = p[p.year_month.between("2018-01", "2022-05")].merge(
        traffic[["airport", "route", "year_month", "passengers"]],
        on=["airport", "route", "year_month"],
        how="left",
        validate="many_to_one",
    )
    d["positive_eligible"] = (d.sales > 0) & (d.transactions > 0) & (d.passengers > 0)
    return d, prepost(d[d.positive_eligible].copy())


def fit(d, label, monthly=True):
    d = d.sort_values(["store_id", "year_month"]).reset_index(drop=True)
    period = d.year_month if monthly else d.year.astype(str)
    lev = sorted(period[d.year >= 2020].unique())
    cells = [(g, t) for g in GROUPS for t in lev if ((d.industry == g) & (period == t)).any()]
    D = np.column_stack([((d.industry == g) & (period == t)).to_numpy(float) for g, t in cells])
    cid = code(d.store_id)
    ct = code(d.year_month)
    ci = code(list(zip(d.store_id, d.year_month)))
    F = np.eye(cid.max() + 1)[cid]
    M = pd.get_dummies(d.month, dtype=float).to_numpy()[:, 1:]
    X = np.column_stack([D, F, M])
    q = len(cells)
    _, rr, piv = linalg.qr(X, mode="economic", pivoting=True, check_finite=False)
    tol = max(X.shape) * np.finfo(float).eps * abs(rr[0, 0])
    rank = int((abs(np.diag(rr)) > tol).sum())
    if rank < X.shape[1]:
        keep = sorted(piv[:rank])
        check(label + "_shock_identification", len(keep), set(range(q)).issubset(keep))
        X = X[:, keep]
    inv = linalg.cho_solve(
        linalg.cho_factor(X.T @ X, check_finite=False), np.eye(X.shape[1]), check_finite=False
    )
    ls = np.log(d.sales.to_numpy())
    lq = np.log(d.transactions.to_numpy())
    lp = np.log(d.passengers.to_numpy())
    Y = np.column_stack([ls, lq, ls - lq, lp, lq - lp, lp - ls])
    B = inv @ (X.T @ Y)
    U = Y - X @ B
    H = X @ inv[:, :q]
    df = int(min(cid.max() + 1, ct.max() + 1) - 1)
    crit = stats.t.ppf(0.975, df)
    fam_pax = 2 * q
    fam_sales = q
    c_pax = stats.t.ppf(1 - 0.05 / (2 * fam_pax), df)
    c_sales = stats.t.ppf(1 - 0.05 / (2 * fam_sales), df)
    rows = []
    n = len(d)
    for j, o in enumerate(OUTCOMES):
        v = []
        for cc in [cid, ct, ci]:
            G = int(cc.max() + 1)
            sums = np.zeros((G, q))
            np.add.at(sums, cc, H * U[:, j, None])
            v.append((G / (G - 1)) * ((n - 1) / (n - rank)) * (sums.T @ sums))
        two = v[0] + v[1] - v[2]
        plus = v[0] + v[1]
        for k, (g, t) in enumerate(cells):
            beta = float(B[k, j])
            variance = float(two[k, k])
            vp = float(plus[k, k])
            valid = variance > 0
            se = math.sqrt(variance) if valid else np.nan
            sep = math.sqrt(vp)
            simcrit = c_pax if o in ["passengers", "pax_burden"] else c_sales
            family = fam_pax if o in ["passengers", "pax_burden"] else fam_sales
            rows.append(
                dict(
                    scenario=label,
                    frequency="monthly" if monthly else "annual",
                    industry=EN[g],
                    period=t,
                    outcome=o,
                    coefficient=beta,
                    index=math.exp(beta),
                    variance_two_way=variance,
                    se_two_way=se,
                    nonpositive_variance=not valid,
                    p_two_way_t=float(2 * stats.t.sf(abs(beta / se), df)) if valid else np.nan,
                    ci95_lower=math.exp(beta - crit * se) if valid else np.nan,
                    ci95_upper=math.exp(beta + crit * se) if valid else np.nan,
                    se_component_sum=sep,
                    simultaneous_lower=math.exp(beta - simcrit * sep),
                    simultaneous_upper=math.exp(beta + simcrit * sep),
                    simultaneous_family_size=family,
                    simultaneous_critical=simcrit,
                    cluster_t_df=df,
                    n_obs=n,
                    n_ids=int(cid.max() + 1),
                    n_category_ids=int(d.loc[d.industry == g, "store_id"].nunique()),
                    n_yearmonths=int(ct.max() + 1),
                    full_design_rank=rank,
                )
            )
    err = float(
        max(abs(B[:q, 0] - B[:q, 1] - B[:q, 2]).max(), abs(B[:q, 5] - B[:q, 3] + B[:q, 0]).max())
    )
    check(label + ("_monthly" if monthly else "_annual") + "_accounting_identity", err, err < 1e-8)
    print(
        label,
        "monthly" if monthly else "annual",
        n,
        d.store_id.nunique(),
        "identity",
        err,
        flush=True,
    )
    return pd.DataFrame(rows)


def interval(x, c, h):
    x = float(np.min(x))
    if x >= 1:
        return 0.0, 1.0, True
    if x <= 0:
        return (1.0, 1.0, True) if h == 0 else (np.nan, np.nan, False)
    lo = max(0.0, (1 - c * x) / (1 - x))
    hi = min(1.0, (1 - h) / (1 - x))
    return lo, hi, lo <= hi + 1e-12


def summarize(est, c=1.5, h=0.8):
    rec = []
    paths = []
    for (scenario, g), d in est.groupby(["scenario", "industry"], sort=False):
        p = d.pivot(index="period", columns="outcome", values="index").sort_index()
        lo = d.pivot(index="period", columns="outcome", values="simultaneous_lower").sort_index()
        hi = d.pivot(index="period", columns="outcome", values="simultaneous_upper").sort_index()
        x = p.sales
        n = p.passengers
        b = p.pax_burden
        check(
            scenario + "_" + g + "_burden_identity",
            float(abs(n / x - b).max()),
            np.allclose(n / x, b, rtol=1e-8, atol=1e-10),
        )
        pax = (n >= h) & (b <= c)
        mixed = c * x >= h
        definite = (lo.passengers >= h) & (hi.pax_burden <= c)
        possible = (hi.passengers >= h) & (lo.pax_burden <= c)
        ml, mh, mok = interval(x, c, h)
        il, iu, iok = interval(lo.sales, c, h)
        ol, ou, ook = interval(hi.sales, c, h)
        fixedpasses = {}
        for share in [0.0, 0.5, 1.0]:
            airport = 1 - share + share * x
            burden = airport / x
            fixedpasses[share] = (airport >= h) & (burden <= c)
        rec.append(
            dict(
                scenario=scenario,
                industry=g,
                cap=c,
                floor=h,
                n_months=len(p),
                pax_pass=int(pax.sum()),
                pax_floor_fail=int((n < h).sum()),
                pax_burden_fail=int((b > c).sum()),
                pax_count_lower=int(definite.sum()),
                pax_count_upper=int(possible.sum()),
                fixed_w0_pass=int(fixedpasses[0.0].sum()),
                fixed_w05_pass=int(fixedpasses[0.5].sum()),
                fixed_w1_pass=int(fixedpasses[1.0].sum()),
                mixed_exists=int(mixed.sum()),
                mixed_count_lower=int((c * lo.sales >= h).sum()),
                mixed_count_upper=int((c * hi.sales >= h).sum()),
                mixed_common_share_exists=mok,
                mixed_common_lower=ml if mok else np.nan,
                mixed_common_upper=mh if mok else np.nan,
                mixed_inner_common_exists=iok,
                mixed_outer_common_exists=ook,
                min_sales=float(x.min()),
                min_passengers=float(n.min()),
                max_pax_burden=float(b.max()),
            )
        )
        for t in p.index:
            paths.append(
                dict(
                    scenario=scenario,
                    industry=g,
                    year_month=t,
                    sales_index=x[t],
                    passenger_index=n[t],
                    pax_burden=b[t],
                    cap=c,
                    floor=h,
                    pax_floor_pass=bool(n[t] >= h),
                    pax_burden_pass=bool(b[t] <= c),
                    pax_both_pass=bool(pax[t]),
                    mixed_exists=bool(mixed[t]),
                    fixed_w0_pass=bool(fixedpasses[0.0][t]),
                    fixed_w05_pass=bool(fixedpasses[0.5][t]),
                    fixed_w1_pass=bool(fixedpasses[1.0][t]),
                    pax_definite_pass=bool(definite[t]),
                    pax_possible_pass=bool(possible[t]),
                    sales_lower=lo.sales[t],
                    sales_upper=hi.sales[t],
                    passenger_lower=lo.passengers[t],
                    passenger_upper=hi.passengers[t],
                    pax_burden_lower=lo.pax_burden[t],
                    pax_burden_upper=hi.pax_burden[t],
                )
            )
    return pd.DataFrame(rec), pd.DataFrame(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/weekly"
    )
    ap.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results/monthly"
    )
    args = ap.parse_args()
    inp, out = args.input_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_csv(inp / "weekly_anonymized.csv")
    traffic = pd.read_csv(inp.parent / "traffic/passenger_monthly_2018_2022.csv")
    original = pd.read_csv(inp / "matched_positive_analysis_sample.csv")
    keys = original[["store_id", "year_month"]]
    panels = {}
    native = {}
    flow = []
    alloc_audit = []
    for method in ["week_start", "uniform_7day", "lastweek_closes_may31"]:
        full = allocate(weekly, method)
        panels[method], native[method] = match(full, traffic)
        save(full, out / f"panel_{method}.csv")
        for g, d in full.groupby("industry"):
            alloc_audit.append(
                dict(
                    method=method,
                    industry=EN[g],
                    all_sales=d.sales.sum(),
                    all_transactions=d.transactions.sum(),
                    june_sales=d.loc[d.year_month == "2022-06", "sales"].sum(),
                    june_transactions=d.loc[d.year_month == "2022-06", "transactions"].sum(),
                )
            )
        for g, d in native[method].groupby("industry"):
            flow.append(
                dict(
                    scenario=method + "_native",
                    industry=EN[g],
                    n_obs=len(d),
                    n_ids=d.store_id.nunique(),
                )
            )
    base = original.copy()
    rawcheck = base.merge(
        panels["week_start"][["store_id", "year_month", "sales", "transactions"]],
        on=["store_id", "year_month"],
        suffixes=("_reference", "_rebuilt"),
        validate="one_to_one",
    )
    check("original_sample_raw_reconciliation", len(rawcheck), len(rawcheck) == len(base))
    for v in ["sales", "transactions"]:
        er = float(abs(rawcheck[v + "_reference"] - rawcheck[v + "_rebuilt"]).max())
        check(v + "_raw_reconciliation", er, er < 1e-6)
    common = keys.copy()
    for method in ["uniform_7day", "lastweek_closes_may31"]:
        common = common.merge(
            native[method][["store_id", "year_month"]],
            on=["store_id", "year_month"],
            validate="one_to_one",
        )
    basecommon = prepost(base.merge(common, on=["store_id", "year_month"], validate="one_to_one"))
    common = basecommon[["store_id", "year_month"]]
    weighted = native["uniform_7day"].merge(
        common, on=["store_id", "year_month"], validate="one_to_one"
    )
    truncated = native["lastweek_closes_may31"].merge(
        common, on=["store_id", "year_month"], validate="one_to_one"
    )
    scenarios = {
        "original_main": base,
        "original_common": basecommon,
        "weighted_common": weighted,
        "weighted_lastweek_truncated": truncated,
        "weighted_native": native["uniform_7day"],
    }
    aprbase = prepost(basecommon[basecommon.year_month <= "2022-04"])
    aprkeys = aprbase[["store_id", "year_month"]]
    scenarios["original_common_to_apr2022"] = aprbase
    scenarios["weighted_common_to_apr2022"] = weighted.merge(
        aprkeys, on=["store_id", "year_month"], validate="one_to_one"
    )
    estimates = []
    annual = []
    for label, d in scenarios.items():
        save(d, out / f"analysis_sample_{label}.csv")
        for g, a in d.groupby("industry"):
            flow.append(
                dict(scenario=label, industry=EN[g], n_obs=len(a), n_ids=a.store_id.nunique())
            )
        estimates.append(fit(d, label, True))
        annual.append(fit(d, label, False))
    for label in ["original_common", "weighted_common"]:
        d = scenarios[label]
        for restriction in ["domestic", "domestic_airside"]:
            a = d[d.route == "국내선"]
            if restriction == "domestic_airside":
                a = a[a.zone == "보호구역"]
            annual.append(fit(prepost(a), label + "_" + restriction, False))
    estimates = pd.concat(estimates, ignore_index=True)
    annual = pd.concat(annual, ignore_index=True)
    save(estimates, out / "monthly_estimates.csv")
    save(annual, out / "annual_estimates.csv")
    summary, paths = summarize(estimates)
    save(summary, out / "monthly_feasibility_summary.csv")
    save(paths, out / "monthly_contract_paths.csv")
    old = pd.read_csv(out.parent / "traffic/monthly_fixed_effects_results.csv")
    old.industry = old.industry.map(EN)
    cmp = estimates[estimates.scenario == "original_main"].merge(
        old, on=["industry", "period", "outcome"], suffixes=("_new", "_old")
    )
    check("monthly_reference_cells", len(cmp), len(cmp) == 522)
    check(
        "monthly_reference_coefficients_max_error",
        float(abs(cmp.coefficient_new - cmp.coefficient_old).max()),
        np.allclose(cmp.coefficient_new, cmp.coefficient_old, atol=1e-8),
    )
    seok = cmp.se_two_way_old.notna()
    check(
        "monthly_reference_se_max_error",
        float(abs(cmp.loc[seok, "se_two_way_new"] - cmp.loc[seok, "se_two_way_old"]).max()),
        np.allclose(cmp.loc[seok, "se_two_way_new"], cmp.loc[seok, "se_two_way_old"], atol=1e-8),
    )
    comparisons = []
    for a, b in [
        ("original_common", "weighted_common"),
        ("weighted_common", "weighted_lastweek_truncated"),
        ("original_common_to_apr2022", "weighted_common_to_apr2022"),
    ]:
        z = paths[paths.scenario == a].merge(
            paths[paths.scenario == b],
            on=["industry", "year_month"],
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        for g, d in z.groupby("industry"):
            comparisons.append(
                dict(
                    base=a,
                    alternative=b,
                    industry=g,
                    n_months=len(d),
                    pax_classification_changed=int((d.pax_both_pass_a != d.pax_both_pass_b).sum()),
                    mixed_classification_changed=int((d.mixed_exists_a != d.mixed_exists_b).sum()),
                    max_abs_log_sales_change=float(
                        abs(np.log(d.sales_index_b / d.sales_index_a)).max()
                    ),
                    max_abs_log_pax_burden_change=float(
                        abs(np.log(d.pax_burden_b / d.pax_burden_a)).max()
                    ),
                )
            )
        save(z, out / f"comparison_{a}_vs_{b}.csv")
    save(comparisons, out / "classification_changes.csv")
    save(flow, out / "sample_flow.csv")
    save(alloc_audit, out / "allocation_audit.csv")
    save(CHECKS, out / "validation_checks.csv")
    manifest = [
        dict(
            file=p.name,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            size_bytes=p.stat().st_size,
        )
        for p in sorted(inp.glob("*"))
    ]
    save(manifest, out / "input_manifest.csv")
    meta = dict(
        reference_cap=1.5,
        reference_floor=0.8,
        original_observations=len(base),
        original_ids=base.store_id.nunique(),
        common_observations=len(basecommon),
        common_ids=basecommon.store_id.nunique(),
        weekly_rows=len(weekly),
        weekly_dates=weekly.week_start.nunique(),
        common_support_note="Same positive store-month keys under original and both allocation scenarios; no imputed zeros.",
        inference_note="Component-sum CR1 Bonferroni t rectangles per scenario; approximate sensitivity, not exact finite-sample confidence.",
        source="POS and passenger panels",
        method="Uniform daily allocation of weekly totals, with seven-day coverage assumed; endpoint alternative closes final week May31.",
    )
    (out / "analysis_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

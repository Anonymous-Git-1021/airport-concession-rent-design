from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

G = ["면세점업", "식음료업", "판매업"]
EN = {"면세점업": "Duty-free", "식음료업": "Food and beverage", "판매업": "Retail"}
STAT = ["retained", "baseline_only_positive", "post_only_positive", "no_positive"]


def save(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def pos_mask(d):
    return (
        (d.sales > 0)
        & (d.transactions > 0)
        & np.isfinite(d.sales / d.transactions)
        & np.isfinite(d.sales)
        & np.isfinite(d.transactions)
    )


def prep_stores(d, meta):
    d = d.copy()
    d["positive"] = pos_mask(d)
    d["baseline"] = d.year < 2020
    d["post"] = d.year >= 2020
    d["base_positive"] = d.positive & d.baseline
    d["post_positive"] = d.positive & d.post
    s = d.groupby("store_id").agg(
        industry=("industry", "first"),
        airport=("airport", "first"),
        route=("domestic_international", "first"),
        zone=("landside_airside", "first"),
        bid_type=("bid_type", "first"),
        n_recorded=("year_month", "size"),
        n_positive=("positive", "sum"),
        n_baseline_recorded=("baseline", "sum"),
        n_post_recorded=("post", "sum"),
        n_baseline_positive=("base_positive", "sum"),
        n_post_positive=("post_positive", "sum"),
        first_record=("year_month", "min"),
        last_record=("year_month", "max"),
    )
    s["status"] = np.select(
        [
            (s.n_baseline_positive > 0) & (s.n_post_positive > 0),
            (s.n_baseline_positive > 0) & (s.n_post_positive == 0),
            (s.n_baseline_positive == 0) & (s.n_post_positive > 0),
        ],
        STAT[:3],
        default=STAT[3],
    )
    s = s.join(meta.set_index("store_id"))
    return d, s


def residualize(a, c1, c2, tol=1e-11):
    def dm(b, c):
        sums = np.zeros((c.max() + 1, b.shape[1]))
        np.add.at(sums, c, b)
        return b - sums[c] / np.bincount(c)[c, None]

    b = a.copy()
    for j in range(20000):
        old = b.copy()
        b = dm(dm(b, c1), c2)
        if np.max(np.abs(b - old)) < tol:
            return b, j + 1
    raise RuntimeError("Demeaning failed to converge")


def estimate(d, label):
    d = d[pos_mask(d)].copy()
    groups = [g for g in G if (d.industry == g).any()]
    levels = [
        (g, y)
        for g in groups
        for y in [2020, 2021, 2022]
        if ((d.industry == g) & (d.year == y)).any()
    ]
    X = np.column_stack([((d.industry == g) & (d.year == y)).to_numpy(float) for g, y in levels])
    logS = np.log(d.sales.to_numpy(float))
    logQ = np.log(d.transactions.to_numpy(float))
    Y = np.column_stack([logS, logQ, logS - logQ])
    c1 = pd.factorize(d.store_id)[0]
    c2 = pd.factorize(d.month)[0]
    a, iters = residualize(np.column_stack([X, Y]), c1, c2)
    B, _, rank, _ = np.linalg.lstsq(a[:, : len(levels)], a[:, len(levels) :], rcond=None)
    if rank != len(levels):
        raise RuntimeError(f"{label} not identified: rank={rank}/{len(levels)}")
    err = np.max(np.abs(B[:, 0] - B[:, 1] - B[:, 2]))
    assert err < 1e-8
    out = []
    for k, (g, y) in enumerate(levels):
        sub = d[d.industry == g]
        gy = sub[sub.year == y]
        for j, o in enumerate(["sales", "transactions", "average_ticket"]):
            out.append(
                dict(
                    specification=label,
                    industry=g,
                    year=y,
                    outcome=o,
                    coefficient=B[k, j],
                    index=np.exp(B[k, j]),
                    n_obs_model=len(d),
                    n_ids_model=d.store_id.nunique(),
                    n_ids_category=sub.store_id.nunique(),
                    n_obs_category=len(sub),
                    n_ids_category_year=gy.store_id.nunique(),
                    n_obs_category_year=len(gy),
                    decomposition_error=err,
                    iterations=iters,
                )
            )
    return pd.DataFrame(out)


def smd(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    return (np.mean(x) - np.mean(y)) / sd if sd > 0 else np.nan


def main(root):
    out = root / "results/selection"
    out.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(root / "data/selection/all_store_month_anonymized.csv")
    meta = pd.read_csv(
        root / "data/selection/identity_metadata_anonymized.csv",
        dtype={"lease_start_min": str, "lease_end_max": str},
    )
    d, s = prep_stores(d, meta)
    retain = s.index[s.status == "retained"]
    reg = d[d.store_id.isin(retain) & d.positive].copy()
    oldkeys = pd.read_csv(root / "data/selection/original_regression_keys.csv")
    assert set(map(tuple, reg[["store_id", "year_month"]].to_numpy())) == set(
        map(tuple, oldkeys.to_numpy())
    )
    rb = pd.read_csv(root / "data/selection/original_rent_baseline.csv")

    status = (
        pd.crosstab(s.industry, s.status).reindex(index=G, columns=STAT, fill_value=0).reset_index()
    )
    status["total_ids"] = status[STAT].sum(axis=1)
    status["excluded_ids"] = status.total_ids - status.retained
    status["retention_pct_all_ids"] = 100 * status.retained / status.total_ids
    status["baseline_positive_ids"] = status.retained + status.baseline_only_positive
    status["retention_pct_baseline_ids"] = 100 * status.retained / status.baseline_positive_ids
    save(status, out / "selection_counts_by_category.csv")
    flow = []
    for g in G:
        gd = d[d.industry == g]
        gp = gd[gd.positive]
        gr = reg[reg.industry == g]
        flow.append(
            dict(
                industry=g,
                observed_ids=gd.store_id.nunique(),
                observed_months=len(gd),
                positive_ids=gp.store_id.nunique(),
                positive_months=len(gp),
                nonpositive_months=len(gd) - len(gp),
                positive_months_excluded_no_prepost=len(gp) - len(gr),
                retained_ids=gr.store_id.nunique(),
                retained_months=len(gr),
                rent_descriptive_ids=rb.loc[rb.industry == g, "store_id"].nunique(),
            )
        )
    save(pd.DataFrame(flow), out / "sample_flow_by_category.csv")
    record_types = np.select(
        [d.sales < 0, d.sales == 0, d.transactions <= 0],
        ["negative_sales", "zero_sales", "nonpositive_transactions"],
        default="positive",
    )
    non = d[~d.positive].copy()
    non["reason"] = record_types[~d.positive]
    non["id_retained"] = non.store_id.isin(retain)
    save(non, out / "nonpositive_record_audit.csv")

    bs = s[s.status == "baseline_only_positive"].copy()
    bs["recorded_expiry_before2020"] = bs.lease_end_max.fillna("99999999") < "20200101"
    save(bs.reset_index(), out / "baseline_only_record_history.csv")

    yr = (
        reg.groupby(["industry", "year"])
        .agg(positive_months=("year_month", "size"), contributing_ids=("store_id", "nunique"))
        .reset_index()
    )
    save(yr, out / "retained_annual_support.csv")
    cov = []
    for g in G:
        a = s[(s.industry == g) & (s.status == "retained")]
        cov.append(
            dict(
                industry=g,
                retained_ids=len(a),
                min_months=a.n_positive.min(),
                median_months=a.n_positive.median(),
                max_months=a.n_positive.max(),
                ids_with_all_53_positive_months=int((a.n_positive == 53).sum()),
                ids_last_record_before2022=int((a.last_record < "2022-01").sum()),
            )
        )
    save(pd.DataFrame(cov), out / "retained_calendar_coverage.csv")

    b = (
        d[d.baseline]
        .groupby("store_id")
        .agg(
            mean_monthly_sales=("sales", "mean"),
            mean_monthly_transactions=("transactions", "mean"),
            observed_baseline_months=("year_month", "size"),
            median_area=("area", "median"),
            median_annual_rent=("annual_rent", "median"),
        )
    )
    b["baseline_average_ticket"] = b.mean_monthly_sales / b.mean_monthly_transactions
    b["rent_sales_ratio"] = b.median_annual_rent / 12 / b.mean_monthly_sales
    b = b.join(s[["industry", "status", "airport", "route", "zone", "bid_type"]])
    save(b.reset_index(), out / "baseline_store_characteristics.csv")
    metrics = [
        ("mean_monthly_sales", "KRW", "log"),
        ("mean_monthly_transactions", "transactions", "log"),
        ("observed_baseline_months", "months", "level"),
        ("median_area", "square_metres", "log"),
        ("median_annual_rent", "KRW_per_year", "log"),
        ("rent_sales_ratio", "ratio", "log"),
        ("baseline_average_ticket", "KRW_per_transaction", "log"),
    ]
    bal = []
    cat = []
    for g in G:
        a = b[(b.industry == g) & (b.status == "retained")]
        z = b[(b.industry == g) & (b.status == "baseline_only_positive")]
        for v, unit, scale in metrics:
            x = a[v].replace([np.inf, -np.inf], np.nan).dropna()
            y = z[v].replace([np.inf, -np.inf], np.nan).dropna()

            if scale == "log":
                x = x[x > 0]
                y = y[y > 0]
            xx = np.log(x) if scale == "log" else x
            yy = np.log(y) if scale == "log" else y
            bal.append(
                dict(
                    industry=g,
                    variable=v,
                    unit=unit,
                    n_retained=len(x),
                    n_excluded_baseline=len(y),
                    retained_median=x.median(),
                    excluded_median=y.median(),
                    retained_mean=x.mean(),
                    excluded_mean=y.mean(),
                    smd_scale=scale,
                    standardized_mean_difference=smd(xx, yy),
                )
            )
        for v in ["airport", "route", "zone", "bid_type"]:
            levels = sorted(set(a[v].fillna("Missing")) | set(z[v].fillna("Missing")))
            for lev in levels:
                x = (a[v].fillna("Missing") == lev).astype(float)
                y = (z[v].fillna("Missing") == lev).astype(float)
                p1 = x.mean()
                p0 = y.mean()
                den = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
                cat.append(
                    dict(
                        industry=g,
                        variable=v,
                        level=lev,
                        n_retained=len(x),
                        n_excluded_baseline=len(y),
                        retained_n=int(x.sum()),
                        excluded_n=int(y.sum()),
                        retained_proportion=p1,
                        excluded_proportion=p0,
                        standardized_difference=(p1 - p0) / den if den > 0 else np.nan,
                    )
                )
    save(pd.DataFrame(bal), out / "baseline_balance_numeric.csv")
    save(pd.DataFrame(cat), out / "baseline_balance_categories.csv")

    counts = []
    for cohort, ids in [
        ("baseline_positive", s.index[s.n_baseline_positive > 0]),
        ("retained", retain),
    ]:
        for g in G:
            gi = set(ids) & set(s.index[s.industry == g])
            dd = d[d.store_id.isin(gi)]
            for per in pd.period_range("2018-01", "2022-05", freq="M").astype(str):
                p = dd[dd.year_month == per]
                npos = int(p.positive.sum())
                nn = int((~p.positive).sum())
                counts.append(
                    dict(
                        cohort=cohort,
                        industry=g,
                        year_month=per,
                        cohort_ids=len(gi),
                        recorded_positive=npos,
                        recorded_nonpositive=nn,
                        not_recorded=len(gi) - len(p),
                    )
                )
    save(pd.DataFrame(counts), out / "calendar_coverage.csv")

    df = s[s.industry == "면세점업"].copy()
    for y in range(2018, 2023):
        vals = reg[(reg.industry == "면세점업") & (reg.year == y)].groupby("store_id").size()
        allvals = (
            d[(d.industry == "면세점업") & (d.year == y) & d.positive].groupby("store_id").size()
        )
        df[f"positive_months_{y}"] = allvals.reindex(df.index).fillna(0).astype(int)
    save(df.reset_index(), out / "dutyfree_id_support.csv")

    candidates = []
    harm = d.copy()
    for cid, sub in meta.groupby("contract_location_id"):
        if len(sub) < 2:
            continue
        subd = d[d.store_id.isin(sub.store_id)]
        names = sub.name_token.dropna().unique()
        overlap = int((subd.groupby("year_month").store_id.nunique() > 1).sum())
        valid = len(names) == 1 and sub.name_missing.astype(bool).any() and overlap == 0
        candidates.append(
            dict(
                contract_location_id=cid,
                n_ids=len(sub),
                ids=";".join(sub.store_id),
                n_nonmissing_names=len(names),
                overlap_months=overlap,
                eligible_narrow_name_check=valid,
            )
        )
        if valid:
            target = sorted(sub.store_id)[0]
            harm.loc[harm.store_id.isin(sub.store_id), "store_id"] = target
    save(pd.DataFrame(candidates), out / "administrative_id_candidates.csv")

    specs = {
        "original_prepost": reg,
        "all_positive_unbalanced": d[d.positive],
        "baseline_at_least_6": reg[reg.store_id.isin(s.index[s.n_baseline_positive >= 6])],
        "baseline_at_least_12": reg[reg.store_id.isin(s.index[s.n_baseline_positive >= 12])],
    }
    byyear = reg[reg.year >= 2020].groupby("store_id").year.nunique()
    specs["positive_in_each_post_year"] = reg[reg.store_id.isin(byyear.index[byyear == 3])]
    hp = harm[pos_mask(harm)].copy()
    hpre = set(hp[hp.year < 2020].store_id)
    hpost = set(hp[hp.year >= 2020].store_id)
    specs["narrow_missing_name_harmonization"] = hp[hp.store_id.isin(hpre & hpost)]

    traffic = pd.read_csv(root / "data/traffic/passenger_monthly_2018_2022.csv")
    merged = reg.merge(
        traffic[["airport", "route", "year_month", "passengers"]],
        left_on=["airport", "domestic_international", "year_month"],
        right_on=["airport", "route", "year_month"],
        how="left",
        validate="many_to_one",
    )
    pp = merged[merged.passengers > 0]
    keep = set(pp[pp.year < 2020].store_id) & set(pp[pp.year >= 2020].store_id)
    specs["passenger_positive_prepost"] = pp[pp.store_id.isin(keep)]
    mergeflow = []
    for g in G:
        mg = merged[merged.industry == g]
        pg = specs["passenger_positive_prepost"]
        pg = pg[pg.industry == g]
        mergeflow.append(
            dict(
                industry=g,
                original_rows=len(mg),
                missing_route_rows=int(mg.passengers.isna().sum()),
                zero_passenger_rows=int(mg.passengers.eq(0).sum()),
                positive_linked_rows=len(pg),
                positive_linked_ids=pg.store_id.nunique(),
            )
        )
    save(pd.DataFrame(mergeflow), out / "passenger_extension_flow.csv")
    results = []
    for label, sub in specs.items():
        results.append(estimate(sub, label))
        print("fit", label, len(sub), sub.store_id.nunique(), flush=True)
    sens = pd.concat(results, ignore_index=True)

    loo = []
    for sid in sorted(reg.loc[reg.industry == "면세점업", "store_id"].unique()):
        r = estimate(reg[reg.store_id != sid], "leave_out_" + sid)
        r = r[r.industry == "면세점업"].copy()
        r["omitted_id"] = sid
        loo.append(r)
    loo = pd.concat(loo, ignore_index=True)
    save(loo, out / "dutyfree_leave_one_out.csv")

    route_extra = []
    for route in ["국내선", "국제선"]:
        sub = reg[(reg.industry != "면세점업") | (reg.domestic_international == route)]
        r = estimate(sub, "dutyfree_" + ("domestic" if route == "국내선" else "international"))
        route_extra.append(r[r.industry == "면세점업"])
    save(pd.concat(route_extra), out / "dutyfree_route_sensitivity.csv")
    save(sens, out / "reestimated_sample_sensitivity.csv")
    orig = pd.read_csv(root / "data/indices/original_year_estimates.csv")
    checks = []
    for _, r in sens[sens.specification == "original_prepost"].iterrows():
        old = orig[(orig.industry == r.industry) & (orig.year == r.year)].iloc[0]
        oldcol = "coef_" + ("avg_ticket" if r.outcome == "average_ticket" else r.outcome)
        checks.append(
            dict(
                industry=r.industry,
                year=r.year,
                outcome=r.outcome,
                old_coefficient=old[oldcol],
                new_coefficient=r.coefficient,
                difference=r.coefficient - old[oldcol],
            )
        )
    check = pd.DataFrame(checks)
    assert check.difference.abs().max() < 1e-8
    save(check, out / "original_point_reproduction_check.csv")
    losum = (
        loo[loo.outcome == "sales"]
        .groupby("year")
        .agg(
            min_index=("index", "min"),
            max_index=("index", "max"),
            median_index=("index", "median"),
            fits=("index", "size"),
        )
        .reset_index()
    )
    save(losum, out / "dutyfree_leave_one_out_summary.csv")

    amounts = []
    for (g, y), sub in d.groupby(["industry", "year"]):
        rr = sub[sub.store_id.isin(retain) & sub.positive]
        amounts.append(
            dict(
                industry=g,
                year=int(y),
                all_recorded_sales=sub.sales.sum(),
                main_sales=rr.sales.sum(),
                share_main_sales=rr.sales.sum() / sub.sales.sum(),
                all_ids=sub.store_id.nunique(),
                main_ids=rr.store_id.nunique(),
                all_positive_sales=sub.loc[sub.positive, "sales"].sum(),
                main_transactions=rr.transactions.sum(),
                all_recorded_transactions=sub.transactions.sum(),
            )
        )
    save(pd.DataFrame(amounts), out / "annual_observed_sales_coverage.csv")
    totals = []
    for g in G:
        for route in ["All", "국내선", "국제선"]:
            sub = d[(d.industry == g) & (d.month <= 5)]
            if route != "All":
                sub = sub[sub.domestic_international == route]
            yy = sub.groupby("year").sales.sum()
            b0 = (yy.loc[2018] + yy.loc[2019]) / 2
            totals.append(
                dict(
                    industry=g,
                    route=route,
                    sales_2022=yy.loc[2022],
                    baseline_total=b0,
                    all_recorded_total_index_2022=yy.loc[2022] / b0,
                    n_ids_2018=sub.loc[sub.year == 2018, "store_id"].nunique(),
                    n_ids_2019=sub.loc[sub.year == 2019, "store_id"].nunique(),
                    n_ids_2022=sub.loc[sub.year == 2022, "store_id"].nunique(),
                    note="Changing composition; recorded extract totals only; neither same-store recovery nor selection adjustment",
                )
            )
    save(pd.DataFrame(totals), out / "observed_total_recovery_diagnostic.csv")

    save(s.reset_index(), out / "store_selection_audit.csv")
    summary = {
        "total_ids": len(s),
        "retained_ids": len(retain),
        "excluded_ids": len(s) - len(retain),
        "baseline_positive_ids": int((s.n_baseline_positive > 0).sum()),
        "baseline_only_ids": len(bs),
        "baseline_only_ids_with_any_post_record": int((bs.n_post_recorded > 0).sum()),
        "baseline_only_recorded_expiry_before2020": int(bs.recorded_expiry_before2020.sum()),
        "all_months": len(d),
        "positive_months": int(d.positive.sum()),
        "retained_months": len(reg),
        "nonpositive_months": int((~d.positive).sum()),
        "retained_nonpositive_omitted": int((d.store_id.isin(retain) & ~d.positive).sum()),
        "all_53_month_positive_ids": int(((s.status == "retained") & (s.n_positive == 53)).sum()),
        "max_old_point_difference": float(check.difference.abs().max()),
        "source_scope": "Administrative ID histories and observed records.",
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "data/selection").glob("*.csv"))
    }
    (out / "input_manifest.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    main(args.root)

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

G = ["면세점업", "식음료업", "판매업"]
EN = dict(zip(G, ["Duty-free", "F&B", "Retail"]))
AIRPORT = {"Airport_A": "Airport_A", "Airport_C": "Airport_C", "Airport_B": "Airport_B"}
START, END = "2018-01", "2022-05"


def save(d, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False, encoding="utf-8-sig")


def positive(d):
    return (d.sales > 0) & (d.transactions > 0) & np.isfinite(d.sales) & np.isfinite(d.transactions)


def with_groups(d):
    a = d.copy()
    a["airport_group"] = a.airport.map(AIRPORT).fillna(a.airport)
    b = d.copy()
    b["airport_group"] = "All airports"
    return pd.concat([a, b], ignore_index=True)


def pseudonyms(d):
    return {k: f"A{j:04d}" for j, k in enumerate(sorted(d.store_id.unique()), 1)}


def read_panel(path):
    d = pd.read_csv(path)
    d["year_month"] = pd.to_datetime(d.ym).dt.strftime("%Y-%m")
    d["year"] = d.year_month.str[:4].astype(int)
    d["month"] = d.year_month.str[5:].astype(int)
    assert not d.duplicated(["store_id", "year_month"]).any()
    assert d.year_month.between(START, END).all()
    for v in ["sales", "transactions", "annual_rent", "area"]:
        if v in d:
            d[v] = pd.to_numeric(d[v], errors="coerce")
    return d


def stages_and_support(d, reg, passenger, out):
    stages = {"all_recorded": d, "positive_activity": d[positive(d)], "original_prepost_log": reg}
    if passenger is not None:
        stages["passenger_matched_log"] = passenger
    rows = []
    support = []
    for stage, frame in stages.items():
        a = with_groups(frame)
        for (airport, g), sub in a.groupby(["airport_group", "industry"]):
            rows.append(
                dict(
                    stage=stage,
                    airport=airport,
                    industry=g,
                    industry_label=EN[g],
                    ids=sub.store_id.nunique(),
                    store_months=len(sub),
                    first_month=sub.year_month.min(),
                    last_month=sub.year_month.max(),
                )
            )
        for (airport, g, y), sub in a.groupby(["airport_group", "industry", "year"]):
            support.append(
                dict(
                    stage=stage,
                    airport=airport,
                    industry=g,
                    year=int(y),
                    ids=sub.store_id.nunique(),
                    store_months=len(sub),
                    sales_sum=sub.sales.sum(),
                    transactions_sum=sub.transactions.sum(),
                    first_month=sub.year_month.min(),
                    last_month=sub.year_month.max(),
                )
            )
    flow = pd.DataFrame(rows)
    save(flow, out / "sample_flow_by_airport_category.csv")
    support = pd.DataFrame(support)
    totals = support[support.stage == "all_recorded"][
        ["airport", "industry", "year", "sales_sum", "transactions_sum"]
    ].rename(
        columns={"sales_sum": "all_recorded_sales", "transactions_sum": "all_recorded_transactions"}
    )
    support = support.merge(
        totals, on=["airport", "industry", "year"], how="left", validate="many_to_one"
    )
    support["share_of_recorded_net_sales"] = support.sales_sum / support.all_recorded_sales
    support["share_of_recorded_transactions"] = (
        support.transactions_sum / support.all_recorded_transactions
    )
    save(support, out / "category_year_support_coverage.csv")
    return flow, support


def identity_coverage(d, out):
    a = d.copy()
    a["positive"] = positive(a)
    a["baseline_positive"] = a.positive & (a.year < 2020)
    a["post_positive"] = a.positive & (a.year >= 2020)
    s = a.groupby("store_id").agg(
        airport=("airport", "first"),
        industry=("industry", "first"),
        recorded_months=("year_month", "size"),
        positive_months=("positive", "sum"),
        baseline_positive_months=("baseline_positive", "sum"),
        post_positive_months=("post_positive", "sum"),
        first_recorded_month=("year_month", "min"),
        last_recorded_month=("year_month", "max"),
    )
    p = (
        a[a.positive]
        .groupby("store_id")
        .year_month.agg(["min", "max"])
        .rename(columns={"min": "first_positive_month", "max": "last_positive_month"})
    )
    s = s.join(p)
    s["status"] = np.select(
        [
            (s.baseline_positive_months > 0) & (s.post_positive_months > 0),
            s.baseline_positive_months > 0,
            s.post_positive_months > 0,
        ],
        ["retained", "baseline_only_positive", "post_only_positive"],
        default="never_positive",
    )
    sr = with_groups(s.reset_index())
    counts = (
        sr.groupby(["airport_group", "industry", "status"])
        .size()
        .reset_index(name="ids")
        .rename(columns={"airport_group": "airport"})
    )
    save(counts, out / "id_inclusion_status_by_airport_category.csv")
    firstlast = []
    for typ in ["first_positive_month", "last_positive_month"]:
        p = (
            sr.dropna(subset=[typ])
            .groupby(["airport_group", "industry", "status", typ])
            .size()
            .reset_index(name="ids")
        )
        p = p.rename(columns={"airport_group": "airport", typ: "year_month"})
        p["record_boundary"] = typ
        firstlast.append(p)
    save(pd.concat(firstlast, ignore_index=True), out / "first_last_positive_record_boundaries.csv")
    summary = (
        sr.groupby(["airport_group", "industry", "status"])
        .agg(
            ids=("store_id", "size"),
            min_positive_months=("positive_months", "min"),
            median_positive_months=("positive_months", "median"),
            max_positive_months=("positive_months", "max"),
            earliest_positive=("first_positive_month", "min"),
            latest_positive=("last_positive_month", "max"),
            full_53_recorded_ids=("recorded_months", lambda x: int(x.eq(53).sum())),
            full_53_positive_ids=("positive_months", lambda x: int(x.eq(53).sum())),
        )
        .reset_index()
        .rename(columns={"airport_group": "airport"})
    )
    save(summary, out / "identity_calendar_coverage_summary.csv")
    return s


def aggregate_indices(d, out):
    rows = []

    for (airport, g), a in with_groups(d).groupby(["airport_group", "industry"]):
        sums = (
            a.groupby(["year", "month", "year_month"])
            .agg(
                sales=("sales", "sum"),
                transactions=("transactions", "sum"),
                ids=("store_id", "nunique"),
                records=("store_id", "size"),
            )
            .reset_index()
        )
        base = (
            sums[sums.year < 2020]
            .groupby("month")
            .agg(
                reference_sales=("sales", "mean"),
                reference_transactions=("transactions", "mean"),
                available_reference_years=("year", "nunique"),
            )
        )
        for r in sums[sums.year >= 2020].itertuples():
            if r.month not in base.index:
                continue
            b = base.loc[r.month]
            rows.append(
                dict(
                    sample="all_recorded_changing_composition",
                    airport=airport,
                    industry=g,
                    year=int(r.year),
                    month=int(r.month),
                    year_month=r.year_month,
                    ids=int(r.ids),
                    records=int(r.records),
                    excluded_no_same_month_reference=0,
                    excluded_nonpositive_reference=0,
                    sales=r.sales,
                    transactions=r.transactions,
                    reference_sales=b.reference_sales,
                    reference_transactions=b.reference_transactions,
                    available_reference_years_min=int(b.available_reference_years),
                    available_reference_years_max=int(b.available_reference_years),
                )
            )

        b = (
            a[a.year < 2020]
            .groupby(["store_id", "month"])
            .agg(
                reference_sales=("sales", "mean"),
                reference_transactions=("transactions", "mean"),
                available_reference_years=("year", "nunique"),
            )
            .reset_index()
        )
        post = a[a.year >= 2020].merge(
            b, on=["store_id", "month"], how="left", validate="many_to_one"
        )
        for ym, p in post.groupby("year_month"):
            miss = p.reference_sales.isna() | p.reference_transactions.isna()
            bad = (~miss) & ((p.reference_sales <= 0) | (p.reference_transactions <= 0))
            c = p[~miss & ~bad]
            if len(c) == 0:
                continue
            rows.append(
                dict(
                    sample="pairwise_common_ID_same_calendar_month",
                    airport=airport,
                    industry=g,
                    year=int(c.year.iloc[0]),
                    month=int(c.month.iloc[0]),
                    year_month=ym,
                    ids=c.store_id.nunique(),
                    records=len(c),
                    excluded_no_same_month_reference=int(miss.sum()),
                    excluded_nonpositive_reference=int(bad.sum()),
                    sales=c.sales.sum(),
                    transactions=c.transactions.sum(),
                    reference_sales=c.reference_sales.sum(),
                    reference_transactions=c.reference_transactions.sum(),
                    available_reference_years_min=int(c.available_reference_years.min()),
                    available_reference_years_max=int(c.available_reference_years.max()),
                )
            )
    m = pd.DataFrame(rows)
    m["sales_index"] = m.sales / m.reference_sales
    m["transaction_index"] = m.transactions / m.reference_transactions
    m["ticket_index"] = (m.sales / m.transactions) / (m.reference_sales / m.reference_transactions)
    m["decomposition_error"] = m.sales_index - m.transaction_index * m.ticket_index
    assert m.decomposition_error.abs().max() < 1e-10
    save(m, out / "aggregate_monthly_recovery_indices.csv")
    period_rows = []
    for period, y, maxmonth in [
        ("2020_full_year", 2020, 12),
        ("2021_full_year", 2021, 12),
        ("2022_Jan_May", 2022, 5),
    ]:
        x = m[(m.year == y) & (m.month <= maxmonth)]
        for (sample, airport, g), p in x.groupby(["sample", "airport", "industry"]):
            s, q, bs, bq = p[
                ["sales", "transactions", "reference_sales", "reference_transactions"]
            ].sum()
            period_rows.append(
                dict(
                    sample=sample,
                    airport=airport,
                    industry=g,
                    period=period,
                    months=p.year_month.nunique(),
                    min_ids_per_month=int(p.ids.min()),
                    max_ids_per_month=int(p.ids.max()),
                    store_months=int(p.records.sum()),
                    excluded_no_same_month_reference=int(p.excluded_no_same_month_reference.sum()),
                    excluded_nonpositive_reference=int(p.excluded_nonpositive_reference.sum()),
                    sales=s,
                    transactions=q,
                    reference_sales=bs,
                    reference_transactions=bq,
                    sales_index=s / bs,
                    transaction_index=q / bq,
                    ticket_index=(s / q) / (bs / bq),
                )
            )
    annual = pd.DataFrame(period_rows)
    save(annual, out / "aggregate_period_recovery_indices.csv")

    maps = []
    for (sample, airport, g), a in m.groupby(["sample", "airport", "industry"]):
        xx = a.sales_index.to_numpy(float)
        valid = np.isfinite(xx) & (xx > 0)
        x = xx[valid]
        if not len(x):
            continue
        xmin = float(x.min())
        for cap, floor in [(1.5, 0.8), (2.0, 0.8), (3.0, 0.8), (2.0, 0.5), (3.0, 0.5)]:
            maps.append(
                dict(
                    sample=sample,
                    airport=airport,
                    industry=g,
                    cap=cap,
                    floor=floor,
                    months=len(a),
                    positive_months=len(x),
                    observed_zero_sales_months=int(np.sum(xx == 0)),
                    observed_negative_sales_months=int(np.sum(xx < 0)),
                    absent_months=29 - len(a),
                    feasible_positive_months=int((cap * x >= floor).sum()),
                    min_positive_index=xmin,
                    all_available_positive_months_feasible=bool(cap * xmin >= floor),
                    full_29_month_positive_path=bool(len(a) == 29 and valid.all()),
                    maximum_floor_at_cap_on_positive_subpath=min(1.0, cap * xmin),
                )
            )
    save(pd.DataFrame(maps), out / "aggregate_path_feasibility_diagnostics.csv")
    return m, annual


def balanced_samples(d, out):
    pos = d[positive(d)].copy()
    definitions = {
        "full_53_months_positive": list(pd.period_range(START, END, freq="M").astype(str)),
        "2019_Jan_to_2022_May_positive": list(
            pd.period_range("2019-01", END, freq="M").astype(str)
        ),
        "Jan_May_all_five_years_positive": [
            f"{y}-{m:02d}" for y in range(2018, 2023) for m in range(1, 6)
        ],
        "Jan_May_2019_and_2022_positive": [
            f"{y}-{m:02d}" for y in [2019, 2022] for m in range(1, 6)
        ],
    }
    counts, indices, eligibility = [], [], []
    for name, required in definitions.items():
        sel = pos[pos.year_month.isin(required)]
        freq = sel.groupby("store_id").year_month.nunique()
        ids = set(freq[freq == len(required)].index)
        z = sel[sel.store_id.isin(ids)].copy()
        for airport in ["All airports"] + sorted(AIRPORT.values()):
            for g in G:
                a = z[z.industry == g]
                if airport != "All airports":
                    a = a[a.airport.map(AIRPORT) == airport]
                counts.append(
                    dict(
                        specification=name,
                        airport=airport,
                        industry=g,
                        required_months=len(required),
                        ids=a.store_id.nunique(),
                        store_months=len(a),
                    )
                )
        eligibility.extend(
            dict(specification=name, store_id=s, required_months=len(required)) for s in sorted(ids)
        )

        for (airport, g), a in with_groups(z[z.month <= 5]).groupby(["airport_group", "industry"]):
            totals = a.groupby("year").agg(
                sales=("sales", "sum"),
                transactions=("transactions", "sum"),
                ids=("store_id", "nunique"),
                records=("store_id", "size"),
            )
            base = totals.loc[totals.index < 2020]
            if base.empty:
                continue
            bs, bq = base.sales.mean(), base.transactions.mean()
            for y, r in totals.loc[totals.index >= 2020].iterrows():
                indices.append(
                    dict(
                        specification=name,
                        airport=airport,
                        industry=g,
                        year=int(y),
                        period="Jan_May",
                        reference_years=";".join(map(str, base.index)),
                        ids=int(r.ids),
                        store_months=int(r.records),
                        sales=r.sales,
                        transactions=r.transactions,
                        reference_sales=bs,
                        reference_transactions=bq,
                        sales_index=r.sales / bs,
                        transaction_index=r.transactions / bq,
                        ticket_index=(r.sales / r.transactions) / (bs / bq),
                    )
                )
    counts = pd.DataFrame(counts)
    save(counts, out / "balanced_sample_eligibility.csv")
    save(pd.DataFrame(indices), out / "balanced_Jan_May_aggregate_indices.csv")
    e = pd.DataFrame(eligibility)
    if len(e):
        e.store_id = e.store_id.map(pseudonyms(d))
    save(e, out / "balanced_sample_anonymized_keys.csv")
    return counts


def balanced_log_fe(d, out):
    pos = d[positive(d)].copy()
    freq = pos.groupby("store_id").year_month.nunique()
    ids = set(freq[freq.eq(53)].index)
    a = pos[pos.store_id.isin(ids)].copy()
    groups = [g for g in G if (a.industry == g).any()]
    levels = [(g, y) for g in groups for y in [2020, 2021, 2022]]
    X = np.column_stack([((a.industry == g) & (a.year == y)).to_numpy(float) for g, y in levels])
    ls = np.log(a.sales.to_numpy(float))
    lq = np.log(a.transactions.to_numpy(float))
    Y = np.column_stack([ls, lq, ls - lq])
    c1 = pd.factorize(a.store_id)[0]
    c2 = pd.factorize(a.month)[0]
    z = np.column_stack([X, Y])
    for it in range(10000):
        old = z.copy()
        for c in [c1, c2]:
            sums = np.zeros((int(c.max()) + 1, z.shape[1]))
            np.add.at(sums, c, z)
            z = z - sums[c] / np.bincount(c)[c, None]
        if np.max(np.abs(z - old)) < 1e-12:
            break
    else:
        raise RuntimeError("Balanced FE demeaning did not converge")
    beta, _, rank, _ = np.linalg.lstsq(z[:, : len(levels)], z[:, len(levels) :], rcond=None)
    if rank != len(levels):
        raise RuntimeError(f"Balanced shock coefficients not identified: {rank}/{len(levels)}")
    error = float(np.max(np.abs(beta[:, 0] - beta[:, 1] - beta[:, 2])))
    assert error < 1e-9
    rows = []
    for j, (g, y) in enumerate(levels):
        sub = a[a.industry == g]
        cell = sub[sub.year == y]
        for k, outcome in enumerate(["sales", "transactions", "average_ticket"]):
            rows.append(
                dict(
                    specification="strict_53_month_positive_balanced_IDs",
                    industry=g,
                    year=y,
                    outcome=outcome,
                    coefficient=beta[j, k],
                    index=np.exp(beta[j, k]),
                    model_ids=a.store_id.nunique(),
                    model_store_months=len(a),
                    category_ids=sub.store_id.nunique(),
                    category_store_months=len(sub),
                    year_cell_ids=cell.store_id.nunique(),
                    year_cell_store_months=len(cell),
                    identified_shock_regressor_rank=int(rank),
                    iterations=it + 1,
                    decomposition_error=error,
                    inference_status="point_estimate_only_small_selected_cohort_no_duty_free",
                )
            )
    save(pd.DataFrame(rows), out / "strict_balanced_log_FE_point_estimates.csv")


def weighted_quantile(v, w, quantile):
    good = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = np.asarray(v)[good], np.asarray(w)[good]
    if len(v) == 0:
        return np.nan
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    return float(v[np.searchsorted(np.cumsum(w), quantile * w.sum(), side="left")])


def rent_audit(d, out):
    rows = []
    for (airport, g), a in with_groups(d).groupby(["airport_group", "industry"]):
        v = a.annual_rent
        n = a.groupby("store_id").annual_rent.nunique()
        base = a[a.year < 2020]
        nb = base.groupby("store_id").annual_rent.nunique()
        rows.append(
            dict(
                airport=airport,
                industry=g,
                ids=a.store_id.nunique(),
                store_months=len(a),
                missing_rent_rows=int(v.isna().sum()),
                zero_rent_rows=int(v.eq(0).sum()),
                negative_rent_rows=int(v.lt(0).sum()),
                positive_rent_rows=int(v.gt(0).sum()),
                ids_with_any_missing_rent=a.loc[v.isna(), "store_id"].nunique(),
                ids_with_any_zero_rent=a.loc[v.eq(0), "store_id"].nunique(),
                ids_with_multiple_rent_values=int(n.gt(1).sum()),
                baseline_ids_with_multiple_rent_values=int(nb.gt(1).sum()),
                maximum_distinct_rents=int(n.max()),
            )
        )
    rent_counts = pd.DataFrame(rows)
    save(rent_counts, out / "rent_monthly_field_audit.csv")
    base = (
        d[d.year < 2020]
        .sort_values(["store_id", "year_month"])
        .groupby("store_id")
        .agg(
            airport=("airport", "first"),
            industry=("industry", "first"),
            mean_sales=("sales", "mean"),
            recorded_baseline_months=("sales", "size"),
            first_annual_rent=("annual_rent", "first"),
            median_annual_rent=("annual_rent", "median"),
            distinct_baseline_rents=("annual_rent", "nunique"),
        )
        .reset_index()
    )
    qrows = []
    for method in ["first_annual_rent", "median_annual_rent"]:
        b = base[(base.mean_sales > 0) & (base[method] > 0)].copy()
        b["ratio"] = b[method] / 12 / b.mean_sales
        for (airport, g), a in with_groups(b).groupby(["airport_group", "industry"]):
            for scheme, weights in [
                ("equal_ID_linear_interpolation", None),
                ("baseline_mean_sales_weighted_empirical_CDF", a.mean_sales),
                ("baseline_observed_months_weighted_empirical_CDF", a.recorded_baseline_months),
            ]:
                med = (
                    a.ratio.median()
                    if weights is None
                    else weighted_quantile(a.ratio.to_numpy(), weights.to_numpy(), 0.5)
                )
                q75 = (
                    a.ratio.quantile(0.75)
                    if weights is None
                    else weighted_quantile(a.ratio.to_numpy(), weights.to_numpy(), 0.75)
                )
                qrows.append(
                    dict(
                        airport=airport,
                        industry=g,
                        reference_rent_rule=method,
                        weighting=scheme,
                        ids=a.store_id.nunique(),
                        median_rent_sales_ratio=med,
                        q75_rent_sales_ratio=q75,
                        mean_ratio_unweighted=a.ratio.mean(),
                    )
                )
    quantiles = pd.DataFrame(qrows)
    save(quantiles, out / "rent_baseline_quantile_sensitivity.csv")

    a = d[(d.year < 2020) & (d.annual_rent > 0) & (d.sales > 0)].copy()
    a["ratio"] = a.annual_rent / 12 / a.sales
    qm = (
        with_groups(a)
        .groupby(["airport_group", "industry"])
        .agg(
            store_months=("ratio", "size"),
            ids=("store_id", "nunique"),
            median_monthly_rent_sales=("ratio", "median"),
            q75_monthly_rent_sales=("ratio", lambda x: x.quantile(0.75)),
        )
        .reset_index()
        .rename(columns={"airport_group": "airport"})
    )
    save(qm, out / "rent_positive_monthly_ratio_distribution.csv")
    return rent_counts, quantiles


def main(args):
    inp, out = args.input_root, args.outdir
    out.mkdir(parents=True, exist_ok=True)
    d = read_panel(inp / "panel/store_month_panel.csv")
    pos = d[positive(d)].copy()
    kept = set(pos.loc[pos.year < 2020, "store_id"]) & set(pos.loc[pos.year >= 2020, "store_id"])
    reg = pos[pos.store_id.isin(kept)].copy()
    checks = {
        "processed_rows": len(d),
        "processed_ids": d.store_id.nunique(),
        "positive_rows": len(pos),
        "positive_ids": pos.store_id.nunique(),
        "original_regression_rows": len(reg),
        "original_regression_ids": reg.store_id.nunique(),
    }
    supplied_reg = inp / "panel/regression_sample.csv"
    if supplied_reg.exists():
        r = pd.read_csv(supplied_reg)
        checks["original_regression_key_sets_equal"] = set(
            map(tuple, reg[["store_id", "year_month"]].to_numpy())
        ) == set(map(tuple, r[["store_id", "year_month"]].to_numpy()))
        assert checks["original_regression_key_sets_equal"]
    passenger = None
    pp = args.passenger_sample
    if pp is not None:
        if pp.exists():
            passenger = pd.read_csv(pp)
            checks["passenger_rows"] = len(passenger)
            checks["passenger_ids"] = passenger.store_id.nunique()

            join = ["airport", "industry", "year_month", "sales", "transactions", "annual_rent"]
            r = reg[join].value_counts(dropna=False).rename("available").reset_index()
            p = passenger[join].value_counts(dropna=False).rename("matched").reset_index()
            z = p.merge(r, on=join, how="left", validate="one_to_one")
            checks["passenger_records_supported_by_original_POS"] = bool(
                (z.available.fillna(0) >= z.matched).all()
            )
            assert checks["passenger_records_supported_by_original_POS"]
    print("Panel counts", checks, flush=True)
    flow, support = stages_and_support(d, reg, passenger, out)
    identity_coverage(d, out)
    monthly, annual = aggregate_indices(d, out)
    save(
        annual[annual.airport.eq("All airports")], out / "aggregate_nine_period_cells_by_method.csv"
    )
    balanced = balanced_samples(d, out)
    balanced_log_fe(d, out)
    rents, quantiles = rent_audit(d, out)

    checks["max_aggregate_decomposition_error"] = float(monthly.decomposition_error.abs().max())
    checks["all_records_preserved_in_input"] = len(d) == len(
        d.drop_duplicates(["store_id", "year_month"])
    )
    checks["output_identifiers_pseudonymized"] = bool(d.store_id.str.match(r"^A\d{4}$").all())
    (out / "audit_summary.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifests = {
        str(p.relative_to(inp)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [inp / "panel/store_month_panel.csv", supplied_reg]
        if p.exists()
    }
    (out / "input_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--passenger-sample", type=Path, required=True)
    main(ap.parse_args())

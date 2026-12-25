from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["면세점업", "식음료업", "판매업"]
OUTCOMES = ["sales", "transactions", "ticket", "passengers", "intensity", "pax_burden"]


def read_csv(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    if not rows:
        return
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def prepost(rows):
    pre = {r["store_id"] for r in rows if r["year"] < 2020}
    post = {r["store_id"] for r in rows if r["year"] >= 2020}
    return [r for r in rows if r["store_id"] in pre & post]


def codes(vals):
    _, c = np.unique(np.asarray(vals, dtype=str), return_inverse=True)
    return c


def demean(a, c):
    n = int(c.max()) + 1
    totals = np.zeros((n, a.shape[1]))
    np.add.at(totals, c, a)
    return a - totals[c] / np.bincount(c, minlength=n)[c, None]


def absorb(a, c1, c2):
    a = a.copy()
    for j in range(20000):
        old = a.copy()
        a = demean(demean(a, c1), c2)
        if np.max(np.abs(a - old)) < 1e-11:
            return a, j + 1
    raise RuntimeError("Fixed effect alternating projections failed to converge")


def cluster_meat(scores, c):
    g = int(c.max()) + 1
    sums = np.zeros((g, scores.shape[1]))
    np.add.at(sums, c, scores)
    return sums.T @ sums, g


def fit(rows, label, monthly=False, include_p=True):
    if not rows:
        return []
    groups = [g for g in GROUPS if any(r["industry"] == g for r in rows)]
    if monthly:
        levels = [
            (g, ym)
            for g in groups
            for ym in sorted(
                {r["year_month"] for r in rows if r["year"] >= 2020 and r["industry"] == g}
            )
        ]
    else:
        levels = [
            (g, str(y))
            for g in groups
            for y in [2020, 2021, 2022]
            if any(r["industry"] == g and r["year"] == y for r in rows)
        ]
    n = len(rows)
    k = len(levels)
    D = np.array(
        [
            [
                int(r["industry"] == g and (r["year_month"] if monthly else str(r["year"])) == per)
                for g, per in levels
            ]
            for r in rows
        ],
        float,
    )
    c1 = codes([r["store_id"] for r in rows])
    c2 = codes([str(r["month"]) for r in rows])
    ct = codes([r["year_month"] for r in rows])
    ci = codes([r["store_id"] + "|" + r["year_month"] for r in rows])
    Y = []
    for r in rows:
        ls = math.log(r["sales"])
        lq = math.log(r["transactions"])
        arr = [ls, lq, ls - lq]
        if include_p:
            lp = math.log(r["passengers"])
            arr += [lp, lq - lp, lp - ls]
        Y.append(arr)
    Y = np.asarray(Y)
    M, iters = absorb(np.column_stack([D, Y]), c1, c2)
    X = M[:, :k]
    YR = M[:, k:]
    B, _, rank, _ = np.linalg.lstsq(X, YR, rcond=None)
    if rank < k:
        raise RuntimeError(f"Unidentified shock coefficients in {label}: rank {rank}/{k}")

    F = np.column_stack([np.eye(c1.max() + 1)[c1], np.eye(c2.max() + 1)[c2][:, 1:]])
    rank_fe = np.linalg.matrix_rank(F)
    rank_all = rank_fe + k
    E = YR - X @ B
    bread = np.linalg.inv(X.T @ X)
    ns = int(c1.max() + 1)
    nt = int(ct.max() + 1)
    df = max(1, min(ns, nt) - 1)
    cols = OUTCOMES[: Y.shape[1]]
    results = []
    for j, outcome in enumerate(cols):
        scores = X * E[:, j, None]
        cov = np.zeros((k, k))
        for cc, sgn in [(c1, 1), (ct, 1), (ci, -1)]:
            meat, G = cluster_meat(scores, cc)
            if G < 2:
                continue
            correction = (G / (G - 1)) * ((n - 1) / (n - rank_all))
            cov += sgn * correction * (bread @ meat @ bread)
        var = np.diag(cov)
        ses = np.sqrt(np.maximum(var, 0))
        crit = t_dist.ppf(0.975, df)
        for h, (g, period) in enumerate(levels):
            b = float(B[h, j])
            se = float(ses[h])
            neg = bool(var[h] < 0)
            pval = float(2 * t_dist.sf(abs(b / se), df)) if se > 0 and not neg else None
            results.append(
                {
                    "sample": label,
                    "industry": g,
                    "period": period,
                    "outcome": outcome,
                    "coefficient": b,
                    "se_two_way": None if neg else se,
                    "p_t": pval,
                    "index": math.exp(b),
                    "ci95_lower": None if neg else math.exp(b - crit * se),
                    "ci95_upper": None if neg else math.exp(b + crit * se),
                    "n_obs": n,
                    "n_stores_total": ns,
                    "n_stores_category": len({r["store_id"] for r in rows if r["industry"] == g}),
                    "n_months": nt,
                    "cluster_t_df": df,
                    "negative_variance_flag": neg,
                    "inference_caution": "Very few category stores; do not generalize or rely on conventional significance"
                    if len({r["store_id"] for r in rows if r["industry"] == g}) < 10
                    else "Descriptive cluster inference; only three airports",
                    "projection_iterations": iters,
                }
            )

    err1 = float(np.max(np.abs(B[:, 0] - B[:, 1] - B[:, 2])))
    err2 = float(np.max(np.abs(B[:, 0] - B[:, 3] - B[:, 4] - B[:, 2]))) if include_p else 0
    if max(err1, err2) > 1e-8:
        raise RuntimeError("Decomposition mismatch")
    print(
        label,
        n,
        ns,
        "category stores",
        dict(Counter(r["industry"] for r in {r["store_id"]: r for r in rows}.values())),
        "identity",
        err1,
        err2,
        flush=True,
    )
    return results


def main():
    pmap = {
        (r["airport"], r["route"], r["year_month"]): r
        for r in read_csv(ROOT / "data/traffic/passenger_monthly_2018_2022.csv")
    }
    rows = read_csv(ROOT / "data/traffic/pos_regression_input_anonymized.csv")
    for r in rows:
        for col in ["sales", "transactions", "annual_rent"]:
            r[col] = float(r[col]) if r[col] else float("nan")
        for col in ["year", "month"]:
            r[col] = int(r[col])
        key = (r["airport"], r["route"], r["year_month"])
        p = pmap.get(key)
        r["passengers"] = int(p["passengers"]) if p else None
        r["passenger_source_url"] = p["source_url"] if p else ""
        r["passenger_source_dash"] = p["source_dash"] if p else ""
        r["flow_basis"] = p["flow_basis"] if p else ""
        r["merge_status"] = (
            "route_not_identified"
            if p is None
            else ("zero_reported_traffic" if r["passengers"] == 0 else "positive_traffic")
        )
    write_csv(ROOT / "data/traffic/pos_passenger_merged_audit.csv", rows)
    matched = [r for r in rows if r["passengers"] is not None]
    positive = [r for r in matched if r["passengers"] > 0]
    mainrows = prepost(positive)
    specs = {
        "original_sample": (rows, False),
        "matched_positive": (mainrows, True),
        "domestic_only": (prepost([r for r in positive if r["route"] == "국내선"]), True),
        "international_only": (prepost([r for r in positive if r["route"] == "국제선"]), True),
        "airside_only": (prepost([r for r in positive if r["zone"] == "보호구역"]), True),
        "domestic_airside": (
            prepost([r for r in positive if r["route"] == "국내선" and r["zone"] == "보호구역"]),
            True,
        ),
        "international_airside": (
            prepost([r for r in positive if r["route"] == "국제선" and r["zone"] == "보호구역"]),
            True,
        ),
    }
    result = []
    sample_rows = []
    for label, (sub, incP) in specs.items():
        result.extend(fit(sub, label, include_p=incP))
        for g in GROUPS:
            rr = [r for r in sub if r["industry"] == g]
            sample_rows.append(
                {
                    "sample": label,
                    "industry": g,
                    "observations": len(rr),
                    "stores": len({r["store_id"] for r in rr}),
                    "baseline_obs": sum(r["year"] < 2020 for r in rr),
                    "post_obs": sum(r["year"] >= 2020 for r in rr),
                }
            )
    write_csv(ROOT / "results/traffic/year_fixed_effects_results.csv", result)
    write_csv(ROOT / "results/traffic/sample_counts.csv", sample_rows)
    monthly = fit(mainrows, "matched_positive_monthly", monthly=True)
    write_csv(ROOT / "results/traffic/monthly_fixed_effects_results.csv", monthly)
    write_csv(ROOT / "data/traffic/matched_positive_analysis_sample.csv", mainrows)

    alternate = [dict(r) for r in mainrows]
    for r in alternate:
        if (r["airport"], r["route"], r["year_month"]) == ("Airport_A", "국제선", "2020-02"):
            r["passengers"] = 193620
    alt = fit(alternate, "alternative_Airport_A_Feb2020_count")
    write_csv(ROOT / "results/traffic/source_discrepancy_sensitivity.csv", alt)
    ma = {
        (r["industry"], r["period"], r["outcome"]): r
        for r in result
        if r["sample"] == "matched_positive"
    }
    max_alt = max(
        abs(r["coefficient"] - ma[(r["industry"], r["period"], r["outcome"])]["coefficient"])
        for r in alt
    )

    baseline = defaultdict(list)
    for r in matched:
        if r["year"] < 2020:
            baseline[(r["store_id"], r["month"])].append(r)
    ratios = []
    nobase = 0
    for r in matched:
        if r["year"] < 2020:
            continue
        b = baseline.get((r["store_id"], r["month"]), [])
        if not b:
            nobase += 1
            continue
        S0 = np.mean([v["sales"] for v in b])
        Q0 = np.mean([v["transactions"] for v in b])
        P0 = np.mean([v["passengers"] for v in b])
        if min(S0, Q0, P0) <= 0:
            continue
        x = r["sales"] / S0
        n = r["passengers"] / P0
        q = r["transactions"] / Q0
        a = x / q
        ratios.append(
            {
                "store_id": r["store_id"],
                "industry": r["industry"],
                "airport": r["airport"],
                "route": r["route"],
                "zone": r["zone"],
                "year_month": r["year_month"],
                "year": r["year"],
                "baseline_years_used": ",".join(str(v["year"]) for v in b),
                "sales_index": x,
                "passenger_index": n,
                "transaction_index": q,
                "ticket_index": a,
                "intensity_index": q / n if n > 0 else None,
                "fixed_airport_index": 1.0,
                "sales_linked_airport_index": x,
                "pax_linked_airport_index": n,
                "fixed_burden_multiplier": 1 / x,
                "sales_linked_burden_multiplier": 1.0,
                "pax_linked_burden_multiplier": n / x,
                "passenger_source_dash": r["passenger_source_dash"],
            }
        )
    write_csv(ROOT / "data/traffic/raw_same_month_contract_ratios.csv", ratios)
    summaries = []
    for route in ["ALL", "국내선", "국제선"]:
        for g in GROUPS:
            for y in [2020, 2021, 2022]:
                sub = [
                    r
                    for r in ratios
                    if r["industry"] == g
                    and r["year"] == y
                    and (route == "ALL" or r["route"] == route)
                ]
                if not sub:
                    continue
                o = {
                    "route": route,
                    "industry": g,
                    "year": y,
                    "n_observations": len(sub),
                    "n_stores": len({r["store_id"] for r in sub}),
                    "zero_traffic_rows": sum(r["passenger_index"] == 0 for r in sub),
                }
                for col in [
                    "sales_index",
                    "passenger_index",
                    "transaction_index",
                    "ticket_index",
                    "fixed_burden_multiplier",
                    "pax_linked_burden_multiplier",
                ]:
                    arr = np.array([r[col] for r in sub])
                    o["median_" + col] = float(np.median(arr))
                    o["p25_" + col] = float(np.quantile(arr, 0.25))
                    o["p75_" + col] = float(np.quantile(arr, 0.75))
                o["share_pax_burden_gt_1"] = float(
                    np.mean([r["pax_linked_burden_multiplier"] > 1 for r in sub])
                )
                summaries.append(o)
    write_csv(ROOT / "results/traffic/raw_contract_ratio_summary.csv", summaries)

    traffic = []
    for ap in ["Airport_A", "Airport_C", "Airport_B"]:
        for route in ["국내선", "국제선"]:
            for y in [2020, 2021, 2022]:
                stop = 5 if y == 2022 else 12

                def total(yy):
                    return sum(
                        int(pmap[(ap, route, f"{yy}-{m:02}")]["passengers"])
                        for m in range(1, stop + 1)
                    )

                pre18 = total(2018)
                pre19 = total(2019)
                actual = total(y)
                traffic.append(
                    {
                        "airport": ap,
                        "route": route,
                        "year": y,
                        "months": stop,
                        "passengers_2018_same_months": pre18,
                        "passengers_2019_same_months": pre19,
                        "baseline_mean": (pre18 + pre19) / 2,
                        "passengers_current": actual,
                        "recovery_index": actual / ((pre18 + pre19) / 2),
                    }
                )
    write_csv(ROOT / "results/traffic/official_traffic_recovery.csv", traffic)
    audit = []
    for status in ["route_not_identified", "zero_reported_traffic", "positive_traffic"]:
        for g in GROUPS:
            sub = [r for r in rows if r["merge_status"] == status and r["industry"] == g]
            audit.append(
                {
                    "status": status,
                    "industry": g,
                    "observations": len(sub),
                    "stores": len({r["store_id"] for r in sub}),
                }
            )
    write_csv(ROOT / "results/traffic/merge_audit_summary.csv", audit)
    write_csv(
        ROOT / "results/traffic/zero_traffic_positive_pos_audit.csv",
        [r for r in rows if r["merge_status"] == "zero_reported_traffic"],
    )

    prev = ROOT / "data/indices/original_year_estimates.csv"
    diff = []
    if prev.exists():
        old = {(r["industry"], r["year"]): r for r in read_csv(prev)}
        oldlabel = {"sales": "sales", "transactions": "transactions", "ticket": "avg_ticket"}
        for r in result:
            if r["sample"] != "original_sample":
                continue
            target = float(old[(r["industry"], r["period"])]["coef_" + oldlabel[r["outcome"]]])
            diff.append(
                {
                    "industry": r["industry"],
                    "year": r["period"],
                    "outcome": r["outcome"],
                    "previous_coefficient": target,
                    "reestimated_coefficient": r["coefficient"],
                    "difference": r["coefficient"] - target,
                }
            )
        write_csv(ROOT / "results/traffic/old_point_estimate_reproduction_check.csv", diff)
    summary = {
        "original_n": len(rows),
        "original_stores": len({r["store_id"] for r in rows}),
        "route_matched_n": len(matched),
        "route_matched_stores": len({r["store_id"] for r in matched}),
        "ambiguous_route_n": len(rows) - len(matched),
        "zero_reported_passenger_n": len(matched) - len(positive),
        "main_n": len(mainrows),
        "main_stores": len({r["store_id"] for r in mainrows}),
        "removed_after_postpre_recheck": len(positive) - len(mainrows),
        "raw_ratio_n": len(ratios),
        "post_rows_without_same_calendar_baseline": nobase,
        "max_alt_count_logcoef_change": max_alt,
        "max_original_point_difference": max(abs(d["difference"]) for d in diff) if diff else None,
    }
    (ROOT / "results/traffic/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

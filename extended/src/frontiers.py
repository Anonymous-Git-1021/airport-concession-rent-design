from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/indices"
OUTPUT = ROOT / "results/maps"
LABELS = {"면세점업": "Duty-free", "식음료업": "Food and beverage", "판매업": "Retail"}
TOL = 1e-12


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    if not rows:
        raise ValueError(f"No output rows: {name}")
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(x: float, c: float, h: float):
    if not (math.isfinite(x) and x > 0 and c >= 1 and 0 <= h <= 1):
        raise ValueError("Require x>0, c>=1, and 0<=h<=1.")
    if x >= 1:
        lower, upper = 0.0, 1.0
    else:
        lower = max(0.0, (1.0 - c * x) / (1.0 - x))
        upper = min(1.0, (1.0 - h) / (1.0 - x))
    feasible = lower <= upper + TOL
    strict_hybrid = feasible and upper > 0 and lower < 1
    return lower, upper, feasible, max(0.0, upper - lower) if feasible else 0.0, strict_hybrid


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original = read_csv(INPUT / "original_monthly_hdfe_stress_indices.csv")
    matched = read_csv(ROOT / "results/traffic/monthly_fixed_effects_results.csv")
    annual = read_csv(ROOT / "results/traffic/year_fixed_effects_results.csv")
    paths = defaultdict(list)
    for r in original:
        paths[("Original POS sample", LABELS[r["industry"]])].append(
            (r["ym"], float(r["idx_sales"]))
        )
    for r in matched:
        if r["outcome"] == "sales":
            paths[("Passenger-matched sample", LABELS[r["industry"]])].append(
                (r["period"], float(r["index"]))
            )
    for key in paths:
        paths[key] = sorted(paths[key])
        if len(paths[key]) != 29 or len({m for m, _ in paths[key]}) != 29:
            raise ValueError(f"Expected 29 unique stress months for {key}")
    clean_paths = []
    for (sample, industry), pairs in paths.items():
        for period, x in pairs:
            clean_paths.append(
                dict(sample=sample, industry=industry, period=period, sales_stress_index=x)
            )
    write_csv("monthly_paths.csv", clean_paths)

    caps = np.round(np.arange(1.0, 3.0 + 0.025, 0.05), 10)
    floors = np.round(np.arange(0.0, 1.0 + 0.01, 0.02), 10)
    grid = []
    frontiers = []
    summaries = []
    selected = []
    floor_diag = []
    floor_effect = []
    for (sample, industry), pairs in paths.items():
        months = np.array([p[0] for p in pairs])
        x = np.array([p[1] for p in pairs])
        xmin = float(x.min())
        imin = int(np.argmin(x))
        summaries.append(
            dict(
                sample=sample,
                industry=industry,
                months=len(x),
                mean_index=float(x.mean()),
                min_index=xmin,
                min_month=str(months[imin]),
                max_index=float(x.max()),
                min_cap_for_h_0p80=max(1.0, 0.8 / xmin),
                max_floor_at_c1p5=min(1.0, 1.5 * xmin),
                max_floor_at_c2=min(1.0, 2 * xmin),
                max_floor_at_c3=min(1.0, 3 * xmin),
            )
        )
        for c in caps:
            frontiers.append(
                dict(
                    sample=sample,
                    industry=industry,
                    burden_cap_c=float(c),
                    all_month_max_payment_floor=min(1.0, float(c) * xmin),
                    min_index=xmin,
                )
            )
            for h in floors:
                lo, hi, ok, width, strict = interval(xmin, float(c), float(h))
                coverage = int(np.sum(float(c) * x >= float(h) - TOL))

                individual = [interval(float(v), float(c), float(h)) for v in x]
                assert abs(lo - max(t[0] for t in individual)) < 1e-9
                assert abs(hi - min(t[1] for t in individual)) < 1e-9
                assert ok == (xmin * float(c) >= float(h) - TOL)
                grid.append(
                    dict(
                        sample=sample,
                        industry=industry,
                        c=float(c),
                        h=float(h),
                        feasible_months=coverage,
                        total_months=len(x),
                        month_fraction=coverage / len(x),
                        all_month_feasible=ok,
                        common_w_lower=lo,
                        common_w_upper=hi,
                        common_interval_width=width,
                        strict_hybrid_exists=strict,
                        min_sales_index=xmin,
                        shortfall_index=max(0.0, float(h) - float(c) * xmin),
                    )
                )
        for c, h in [
            (1.25, 0.8),
            (1.5, 0.8),
            (2.0, 0.8),
            (3.0, 0.8),
            (2.0, 0.5),
            (3.0, 0.5),
            (1.5, 0.5),
            (1.5, 0.9),
        ]:
            lo, hi, ok, width, strict = interval(xmin, c, h)
            count = int(np.sum(c * x >= h - TOL))
            selected.append(
                dict(
                    sample=sample,
                    industry=industry,
                    c=c,
                    h=h,
                    feasible_months=count,
                    total_months=len(x),
                    all_month_feasible=ok,
                    common_w_lower=lo,
                    common_w_upper=hi,
                    common_interval_width=width,
                    strict_hybrid_exists=strict,
                )
            )
        for eps in [0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3]:
            xf = np.maximum(x, eps)
            sym = float(np.mean((1 / xf - 1) ** 2))
            down = float(np.mean(np.maximum(1 / xf - 1, 0) ** 2))
            floor_diag.append(
                dict(
                    sample=sample,
                    industry=industry,
                    denominator_floor=eps,
                    exposure_symmetric=sym,
                    exposure_downside_only=down,
                    months_affected=int(np.sum(x < eps)),
                    interpretation="Numerical diagnostic only; not used in main feasibility maps",
                )
            )

            for c, h in [(1.5, 0.8), (3.0, 0.25)]:
                original_n = int(np.sum(c * x >= h - TOL))
                attenuated_n = int(np.sum(c * xf >= h - TOL))
                floor_effect.append(
                    dict(
                        sample=sample,
                        industry=industry,
                        denominator_floor=eps,
                        c=c,
                        h=h,
                        original_feasible_months=original_n,
                        attenuated_feasible_months=attenuated_n,
                        original_all_month=bool(c * xmin >= h - TOL),
                        attenuated_all_month=bool(c * xf.min() >= h - TOL),
                        interpretation="Replacing x by max(x,epsilon) changes the scenario, not data robustness",
                    )
                )
    write_csv("path_summaries.csv", summaries)
    write_csv("feasibility_map_grid.csv", grid)
    write_csv("full_path_frontiers.csv", frontiers)
    write_csv("selected_policy_combinations.csv", selected)
    write_csv("denominator_floor_diagnostics.csv", floor_diag)
    write_csv("floor_attenuation_warning.csv", floor_effect)

    annual_points = []
    annual_maps = []
    context = []
    wanted = {"original_sample", "matched_positive"}
    for r in annual:
        if r["outcome"] == "sales":
            x = float(r["index"])
            low = float(r["ci95_lower"]) if r["ci95_lower"] else math.nan
            high = float(r["ci95_upper"]) if r["ci95_upper"] else math.nan
            industry = LABELS[r["industry"]]
            for c, h in [(1.5, 0.8), (2.0, 0.8), (3.0, 0.8), (1.5, 0.5)]:
                lo, hi, ok, width, strict = interval(x, c, h)
                status = (
                    "interval_unavailable"
                    if not (math.isfinite(low) and math.isfinite(high))
                    else (
                        "feasible_across_pointwise_95pct_interval"
                        if c * low >= h - TOL
                        else (
                            "infeasible_across_pointwise_95pct_interval"
                            if c * high < h - TOL
                            else "classification_sensitive_within_interval"
                        )
                    )
                )
                annual_points.append(
                    dict(
                        sample=r["sample"],
                        industry=industry,
                        period=r["period"],
                        sales_index=x,
                        ci95_lower=low,
                        ci95_upper=high,
                        n_stores_category=int(r["n_stores_category"]),
                        c=c,
                        h=h,
                        w_lower=lo,
                        w_upper=hi,
                        point_feasible=ok,
                        uncertainty_status=status,
                        caution=r["inference_caution"],
                    )
                )
            if r["sample"] in wanted:
                for c in caps:
                    for h in floors:
                        lo, hi, ok, width, strict = interval(x, float(c), float(h))
                        status = (
                            "feasible_across_interval"
                            if c * low >= h - TOL
                            else (
                                "infeasible_across_interval"
                                if c * high < h - TOL
                                else "sensitive_within_interval"
                            )
                        )
                        annual_maps.append(
                            dict(
                                sample=r["sample"],
                                industry=industry,
                                period=r["period"],
                                c=float(c),
                                h=float(h),
                                sales_index=x,
                                point_feasible=ok,
                                w_lower=lo,
                                w_upper=hi,
                                width=width,
                                uncertainty_status=status,
                                ci95_lower=low,
                                ci95_upper=high,
                            )
                        )
        if r["outcome"] == "pax_burden" and r["period"] == "2022":
            context.append(
                dict(
                    sample=r["sample"],
                    industry=LABELS[r["industry"]],
                    period="2022 Jan–May",
                    passenger_linked_burden_index=float(r["index"]),
                    ci95_lower=float(r["ci95_lower"]) if r["ci95_lower"] else math.nan,
                    ci95_upper=float(r["ci95_upper"]) if r["ci95_upper"] else math.nan,
                    n_stores_category=int(r["n_stores_category"]),
                    interpretation="Existing Comment 1 subgroup estimate; not an identified operating-policy effect",
                    caution=r["inference_caution"],
                )
            )
    write_csv("annual_selected_with_uncertainty.csv", annual_points)
    write_csv("annual_feasibility_map_grid.csv", annual_maps)
    write_csv("operating_context_existing_estimates.csv", context)

    rng = np.random.default_rng(20261115)
    max_error = 0.0
    for _ in range(2500):
        x = float(np.exp(rng.uniform(-7, 1)))
        c = float(rng.uniform(1, 5))
        h = float(rng.uniform(0, 1))
        w = float(rng.uniform(0, 1))
        a = 1 - w + w * x
        b = (1 - w) / x + w
        max_error = max(max_error, abs(a - x * b))
        lo, hi, ok, width, strict = interval(x, c, h)
        assert ok == (x * c >= h - TOL)
        if ok:
            mid = (lo + hi) / 2
            aa = 1 - mid + mid * x
            bb = (1 - mid) / x + mid
            assert aa >= h - 1e-10 and bb <= c + 1e-10
    assert interval(1, 1, 1)[:3] == (0.0, 1.0, True)
    assert interval(0.5, 1, 0)[2] and abs(interval(0.5, 1, 0)[0] - 1) < 1e-10
    assert not interval(0.2, 1.5, 0.8)[2]

    xx = 4 / 7
    cc = 1.45
    hh = cc * xx
    one = interval(xx, cc, hh)
    assert one[2] and one[4] and abs(one[0] - one[1]) < 1e-10
    manifest = dict(
        run_type="Deterministic sensitivity of saved estimates; no new regression or new passenger collection",
        stress_window="2020-01 through 2022-05",
        cap_grid=[float(v) for v in caps],
        floor_grid=[float(v) for v in floors],
        combinations_per_sample_category=len(caps) * len(floors),
        path_grid_rows=len(grid),
        annual_grid_rows=len(annual_maps),
        illustrative_range_note="Grid is a transparent policy design range, not an empirically calibrated feasible-policy prior",
        monthly_uncertainty="Not propagated: inherited monthly two-way SEs include non-positive variance flags",
        annual_uncertainty="Existing pointwise 95% intervals transformed monotonically; not simultaneous path coverage",
        identity_test_max_error=max_error,
        random_tests=2500,
        inputs={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                INPUT / "original_monthly_hdfe_stress_indices.csv",
                ROOT / "results/traffic/monthly_fixed_effects_results.csv",
                ROOT / "results/traffic/year_fixed_effects_results.csv",
            ]
        },
    )
    (OUTPUT / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "manifest": manifest,
                "path_summaries": summaries,
                "matched_selected": [
                    r for r in selected if r["sample"] == "Passenger-matched sample"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    run()

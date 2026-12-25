import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from scipy.stats import t

root = Path(__file__).resolve().parents[1]
args = ArgumentParser()
args.add_argument("--manuscript", type=Path, default=root / "paper/Manuscript.docx")
args.add_argument("--out", type=Path, default=root / "checks")
p = args.parse_args()
m = root / "results/monthly"
z = root / "results/zero"
f = root / "results/fe"
p.out.mkdir(exist_ok=True, parents=True)
doc = Document(p.manuscript)
G = ("Duty-free", "F&B", "Retail")
to_en = dict(zip(("면세점업", "식음료업", "판매업"), G))
log = []


def rows(k):
    return [[cell.text.strip() for cell in row.cells] for row in doc.tables[k].rows[1:]]


def save(d, name):
    pd.DataFrame(d).to_csv(
        p.out / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.12g"
    )


def check(table, label, values, expected):
    a, b = " | ".join(map(str, values)), " | ".join(map(str, expected))
    log.append(dict(table=table, row=label, manuscript=a, recomputed=b, match=a == b))


def holm(v):
    v = np.asarray(v)
    order = np.argsort(v)
    out = np.empty(len(v))
    out[order] = np.minimum(1, np.maximum.accumulate(v[order] * np.arange(len(v), 0, -1)))
    return out


def ci(k):
    return f"[{k.ci95_lower:.3f}, {k.ci95_upper:.3f}]"


a0 = pd.read_csv(f / "all_annual_estimates.csv")
for g, year, *v in rows(20):
    dat = a0.query('sample=="original" and industry==@g and period==' + year[:4]).set_index(
        "outcome"
    )
    check(
        "3",
        g + " " + year,
        v,
        [f"{dat.loc[o, 'index']:.3f}" for o in ["sales", "transactions", "avg_ticket"]],
    )
for g, *v in rows(21):
    dat = a0.query('sample=="passenger_matched" and industry==@g and period==2022').set_index(
        "outcome"
    )
    check(
        "4",
        g,
        v,
        [
            f"{dat.loc[o, 'index']:.3f}"
            for o in ["sales", "passengers", "transactions", "intensity", "avg_ticket"]
        ],
    )
save(
    a0.query('sample=="original" and industry=="Retail" and outcome=="avg_ticket"')[
        ["industry", "period", "index", "ci95_lower", "ci95_upper", "p_two_way_t"]
    ],
    "retail_ticket_vs_baseline",
)
for idx, which, name in [(49, "original", "D6"), (50, "passenger_matched", "D7")]:
    ct = pd.read_csv(f / (which + "_annual_contrasts.csv"))
    ct = ct.loc[ct.comparison == "Retail minus F&B"].copy()
    assert len(ct) == 9
    ct["adjusted"] = holm(2 * t.sf(abs(ct.coefficient / ct.se_two_way), ct.cluster_t_df))
    for o, year, *v in rows(idx):
        outcome = {
            "Sales": "sales",
            "Transactions": "transactions",
            "Average ticket": "avg_ticket",
        }[o]
        k = ct.query("outcome==@outcome and period==" + year[:4]).iloc[0]
        check(
            name,
            o + " " + year,
            v,
            [
                f"{k.index_ratio:.3f}",
                ci(k),
                f"{k.p_two_way_t:.3f}",
                f"{k.adjusted:.3f}",
                f"{k.p_store_wcr:.3f}",
            ],
        )


annual = pd.read_csv(m / "annual_estimates.csv")
spec = {"All matched": "", "Domestic": "_domestic", "Domestic airside": "_domestic_airside"}
scen = {"Week start": "original_common", "Calendar days": "weighted_common"}
test_frames = []
for i, (al, sc) in enumerate(scen.items()):
    fit = annual.loc[
        (annual.period == 2022)
        & (annual.outcome == "pax_burden")
        & annual.industry.isin(G[1:])
        & annual.scenario.isin([sc + s for s in spec.values()])
    ].copy()
    assert len(fit) == 6
    fit["p"] = 2 * t.sf(abs(fit.coefficient / fit.se_two_way), fit.cluster_t_df)
    fit["p_adj"] = holm(fit.p)
    fit["value"] = np.exp(fit.coefficient)
    halfwidth = t.ppf(0.975, fit.cluster_t_df) * fit.se_two_way
    fit["ci95_lower"] = np.exp(fit.coefficient - halfwidth)
    fit["ci95_upper"] = np.exp(fit.coefficient + halfwidth)
    test_frames.append(
        fit[["scenario", "industry", "value", "ci95_lower", "ci95_upper", "p", "p_adj"]]
    )
    for sp, g, *v in rows([22, 67][i]):
        k = fit.loc[(fit.scenario == sc + spec[sp]) & (fit.industry == g)].iloc[0]
        leading = [str(k.n_category_ids), f"{k.value:.3f}", ci(k)] if i == 0 else [f"{k.value:.4f}"]
        check(["5", "E5"][i], sp + " " + g, v, leading + [f"{k.p:.4f}", f"{k.p_adj:.4f}"])
save(pd.concat(test_frames), "holm_six")


paths = pd.read_csv(m / "monthly_contract_paths.csv")
X = paths.sales_index
N = paths.passenger_index
assert np.allclose(N / X, paths.pax_burden)
paths["pax"] = (N >= 0.8) & (N <= 1.5 * X)
paths["anymix"] = 1.5 * X >= 0.8
assert not (paths.pax & ~paths.anymix).any()
for w, name in [(0, "fixed"), (0.5, "half"), (1, "full")]:
    a = 1 - w + w * X
    paths[name] = (a >= 0.8) & (a <= 1.5 * X)
paths["lo"] = (paths.passenger_lower >= 0.8) & (paths.pax_burden_upper <= 1.5)
paths["hi"] = (paths.passenger_upper >= 0.8) & (paths.pax_burden_lower <= 1.5)
count = paths.groupby(["scenario", "industry"])[
    ["pax", "fixed", "half", "full", "anymix", "lo", "hi"]
].sum()
save(count.reset_index(), "monthly_counts")
for g, al, *v in rows(27):
    check("10", g + " " + al, v, count.loc[(scen[al], g)].iloc[:5].tolist())
for al, g, *v in rows(58):
    k = count.loc[(scen[al], g)]
    check("E2", g + " " + al, v, [str(k.pax), f"{k.lo}–{k.hi}"])
alloc_scenarios = [
    *scen.values(),
    "weighted_lastweek_truncated",
    "original_common_to_apr2022",
    "weighted_common_to_apr2022",
    "weighted_native",
]
for (al, *v), sc in zip(rows(55), alloc_scenarios, strict=True):
    frame = pd.read_csv(m / ("analysis_sample_" + sc + ".csv"))
    n = paths.loc[paths.scenario == sc].year_month.nunique()
    seq = [" / ".join(str(count.loc[(sc, g), k]) for g in G) for k in ("pax", "anymix")]
    check("E1", al, v, [f"{len(frame):,}", frame.store_id.nunique(), n, *seq])
panel = pd.read_csv(m / "analysis_sample_original_common.csv")
thin = panel.loc[(panel.industry == "면세점업") & panel.year_month.between("2020-04", "2020-09")]
assert thin.year_month.nunique() == 6 and thin.store_id.nunique() == 1
comp = paths.loc[paths.scenario.isin(scen.values())].pivot(
    index=["industry", "year_month"], columns="scenario", values="pax"
)
assert len(comp) == 87 and (comp.original_common == comp.weighted_common).all()

grid = pd.read_csv(root / "results/uncertainty/feasibility_uncertainty_grid.csv")
sales = pd.read_csv(f / "all_monthly_simultaneous_bands.csv")
assert len(grid) == 12546 and not grid.duplicated(["sample", "industry", "c", "h"]).any()
for (sample, g), data in grid.groupby(["sample", "industry"]):
    sm = sales.query("sample==@sample and industry==@g")
    assert len(data) == 2091 and len(sm) == 29
    c = data.c.to_numpy()[:, None]
    h = data.h.to_numpy()[:, None]
    for column, K, allflag in [
        ("index", "K_point", "allmonth_point"),
        ("plus_bonf_lower", "K_lower", "inner_nonempty"),
        ("plus_bonf_upper", "K_upper", "outer_nonempty"),
    ]:
        x = sm[column].to_numpy()[None, :]
        feasible = c * x >= h
        assert (feasible.sum(axis=1) == data[K]).all()
        assert (feasible.all(axis=1) == data[allflag]).all()
        den = np.where(x < 1, 1 - x, 1)
        lo = np.where(x < 1, np.maximum(0, (1 - c * x) / den), 0)
        hi = np.where(x < 1, np.minimum(1, (1 - h) / den), 1)
        assert ((lo <= hi + 1e-12) == feasible).all()
        assert ((lo.max(axis=1) <= hi.min(axis=1) + 1e-12) == data[allflag]).all()
matched = sales.loc[sales["sample"] == "passenger_matched"]
for cap, floor, *v in rows(25):
    h = float(floor.rstrip("%")) / 100
    check(
        "8",
        cap + " " + floor,
        v,
        [
            str(int((float(cap) * matched.loc[matched.industry == g, "index"] >= h).sum()))
            + " / 29"
            for g in G
        ],
    )
for g, *v in rows(26):
    sub = matched.loc[matched.industry == g]
    k = sub.loc[sub["index"].idxmin()]
    x = k["index"]
    check("9", g, v, [f"{x:.6f}", k.period, f"{min(1, 1.5 * x):.3%}", f"{0.8 / x:.3f}"])


base = root
allm = pd.read_csv(base / "data/selection/all_store_month_anonymized.csv")
audit = pd.read_csv(base / "results/selection/store_selection_audit.csv")
assert len(allm) == 5012 and not allm.duplicated(["store_id", "year_month"]).any()
assert audit.store_id.is_unique and audit.store_id.nunique() == 248
assert set(allm.store_id) == set(audit.store_id)
good = allm.loc[(allm.sales > 0) & (allm.transactions > 0)]
before = set(good.query("year<=2019").store_id)
after = set(good.query("year>=2020").store_id)
R = before & after
D = set(good.loc[good.year_month == "2019-12"].store_id)
A = audit.loc[audit.store_id.isin(before - after)]
E = set(A.loc[A.lease_end_max.isna() | (A.lease_end_max >= 20200101), "store_id"])
assert len(A) == 64 and len(E) == 14 and len(R) == 113 and len(D) == 115
assert len(D & R) == 110 and len(R & E) == 0 and len(D & E) == 1
assert A.last_record.max() < "2020-01" and len(A.loc[A.lease_end_max.isna()]) == 3
assert E == set(pd.read_csv(z / "baseline_only_14_identity_audit.csv").store_id)
B = allm.loc[allm.year <= 2019].groupby("store_id").sales.mean()
assert (B.loc[sorted(R | D | E)] > 0).all()
cohorts = {"Retained 113": R, "Dec. 2019 115": D}
groupids = {en: set(audit.loc[audit.industry == ko, "store_id"]) for ko, en in to_en.items()}
last = allm.groupby("store_id").year_month.max()
panelwide = allm.pivot(index="store_id", columns="year_month", values="sales")
months = pd.period_range("2020-01", "2022-05", freq="M").astype(str)


def history(ids):
    idx = sorted(ids)
    obs = panelwide.loc[idx, months]
    ref = B.loc[idx].to_numpy()[:, None]
    missing = obs.isna().to_numpy()
    terminal = last.loc[idx].to_numpy()[:, None] < np.asarray(months)[None, :]
    assert not (terminal & ~missing).any()
    use = ~missing[:, -5:]
    Y = np.nansum(obs.to_numpy()[:, -5:])
    DO = (ref * use).sum()
    DL = (ref * (use | terminal[:, -5:])).sum()
    DC = 5 * ref.sum()
    counts = [
        len(idx),
        f"{terminal.sum():,}",
        f"{(missing & ~terminal).sum():,}",
        int((obs < 0).sum().sum()),
    ]
    return Y, DO, DL, DC, counts


for name, g, *v in rows(24):
    y, do, dl, dc, _ = history(cohorts[name] & groupids[g])
    check("7", name + " " + g, v, [f"{y / k:.2%}" for k in [do, dl, dc]])
for name, g, *v in rows(62):
    check("E3", name + " " + g, v, history(cohorts[name] & groupids[g])[-1])
ratios = []
for g in G:
    ids = groupids[g]
    y, do, dl, dr, _ = history(R & ids)
    de = 5 * B.loc[sorted(E & ids)].sum()
    yf, _, _, df, _ = history((R | E) & ids)
    assert np.isclose(y, yf) and np.isclose(dr + de, df)
    ratios.append(
        dict(
            category=g,
            retained=len(R & ids),
            extra=len(E & ids),
            expanded=len((R | E) & ids),
            extra_in_115=len(D & E & ids),
            extra_last_2018=len(
                A.loc[A.store_id.isin(E & ids) & A.last_record.str.startswith("2018")]
            ),
            observed_113=y / do,
            only_extra_14_zero=y / (do + de),
            all_missing_113_zero=y / dr,
            all_missing_127_zero=y / (dr + de),
            observed_share_of_reference=do / dr,
            extra_reference_over_retained_reference=de / dr,
        )
    )
for (g, *v), row in zip(rows(65), ratios, strict=True):
    assert row["category"] == g
    check(
        "E4",
        g,
        v,
        [row["extra"], row["expanded"]]
        + [
            format(row[k], ".2%")
            for k in ["observed_113", "only_extra_14_zero", "all_missing_127_zero"]
        ],
    )
save(ratios, "cohort_14_sensitivity")


au = root / "results/sample"
selection_dir = root / "results/selection"
unc = root / "results/uncertainty"


def read_summary(folder, file):
    d = pd.read_csv(folder / (file + ".csv"))
    if "industry" in d:
        d["industry"] = d["industry"].replace(to_en)
    return d


def audit(name):
    return read_summary(au, name)


def original(name):
    return read_summary(selection_dir, name)


def pair(x):
    return f"{x.ids:,} / {x.store_months:,}"


def one(frame, **cols):
    for key, val in cols.items():
        frame = frame.loc[frame[key] == val]
    assert len(frame) == 1, (cols, len(frame))
    return frame.iloc[0]


flow = audit("sample_flow_by_airport_category")
for i, ta in [(12, "1"), (44, "D1")]:
    for row in rows(i):
        ap, g, *vs = ["All airports"] + row if i == 12 else row
        check(
            ta,
            ap + " " + g,
            vs,
            [
                pair(one(flow, airport=ap, industry=g, stage=s))
                for s in [
                    "all_recorded",
                    "positive_activity",
                    "original_prepost_log",
                    "passenger_matched_log",
                ]
            ],
        )
selection = original("selection_counts_by_category")
keys = ["retained", "baseline_only_positive", "post_only_positive", "no_positive", "total_ids"]
for g, *vs in rows(13):
    d = selection if g == "Total" else selection.loc[selection.industry == g]
    check("2", g, vs, d[keys].sum().to_list())
yc = audit("category_year_support_coverage")
for i, ta in [(23, "6"), (45, "D2")]:
    for row in rows(i):
        g, yr, *vs = ["Duty-free"] + row if i == 23 else row
        u, w = [
            one(yc, airport="All airports", industry=g, year=int(yr[:4]), stage=s)
            for s in ["all_recorded", "original_prepost_log"]
        ]
        out = [w.ids, w.store_months] if i == 23 else [pair(u), pair(w)]
        check(ta, g + " " + yr, vs, out + [f"{w.share_of_recorded_net_sales:.2%}"])
bl = original("baseline_balance_numeric")
vars_map = {
    "Monthly sales (KRW m)": ("mean_monthly_sales", 1.0e-6),
    "Area (m²)": ("median_area", 1.0),
    "Recorded baseline months": ("observed_baseline_months", 1.0),
    "Positive rent / sales (%)": ("rent_sales_ratio", 100.0),
}
for g, label, *vs in rows(39):
    var, scale = vars_map[label]
    k = one(bl, industry=g, variable=var)
    check(
        "B1",
        g + " " + label,
        vs,
        [
            f"{k.n_retained} / {k.n_excluded_baseline}",
            f"{scale * k.retained_median:,.2f}",
            f"{scale * k.excluded_median:,.2f}",
            f"{k.standardized_mean_difference:.3f}",
        ],
    )
sensitivity = original("reestimated_sample_sensitivity")
models = [
    "original_prepost",
    "all_positive_unbalanced",
    "baseline_at_least_6",
    "baseline_at_least_12",
    "positive_in_each_post_year",
    "narrow_missing_name_harmonization",
    "passenger_positive_prepost",
]
for (name, *vs), spec_name in zip(rows(40), models, strict=True):
    subset = [
        one(sensitivity, specification=spec_name, industry="Duty-free", outcome="sales", year=y)
        for y in range(2020, 2023)
    ]
    check(
        "B2",
        name,
        vs,
        [subset[0].n_ids_category]
        + [f"{k['index']:.6f}" for k in subset]
        + [subset[2].n_ids_category_year],
    )
loo = original("dutyfree_leave_one_out_summary")
for yr, *vs in rows(41):
    k = one(loo, year=int(yr[:4]))
    check("B3", yr, vs, [f"{k.min_index:.6f}", f"{k.max_index:.6f}", int(k.fits)])
for g, *vs in rows(42):
    x = sales.loc[(sales["sample"] == "original") & (sales.industry == g), "index"].to_numpy()
    vals = [np.mean((1 / np.maximum(x, eps) - 1) ** 2) for eps in (0, 0.05, 0.1)]
    check("C1", g, vs, [f"{k:,.3f}" for k in vals])
diag = read_summary(unc, "diagnostic_uncertainty")
for g, eps, *vs in rows(43):
    k = one(diag, sample="original", industry=g, epsilon=0.0 if eps == "None" else 0.1)
    check(
        "C2",
        g + " " + eps,
        vs,
        [
            format(k[key], ".3e" if k[key] >= 1.0e6 else ",.3f")
            for key in ("J_point", "J_lower", "J_upper")
        ],
    )
aggregate = audit("aggregate_period_recovery_indices")
for g, comparison, *vs in rows(46):
    key = {
        "All recorded": "all_recorded_changing_composition",
        "Paired IDs": "pairwise_common_ID_same_calendar_month",
    }[comparison]
    k = one(aggregate, airport="All airports", industry=g, sample=key, period="2022_Jan_May")
    check(
        "D3",
        g + " " + comparison,
        vs,
        [k.store_months]
        + [f"{k[y]:.3f}" for y in ["sales_index", "transaction_index", "ticket_index"]],
    )
balanced = audit("strict_balanced_log_FE_point_estimates")
for g, yr, *vs in rows(47):
    subset = [
        one(balanced, industry=g, year=int(yr[:4]), outcome=o)
        for o in ["sales", "transactions", "average_ticket"]
    ]
    check("D4", g + " " + yr, vs, [subset[0].category_ids] + [f"{k['index']:.3f}" for k in subset])
ppml = read_summary(f, "all_ppml_estimates")
for g, yr, *vs in rows(48):
    keys = dict(industry=g, period=int(yr[:4]), outcome="sales")
    subset = [one(a0, sample="original", **keys)] + [
        one(ppml, sample=s, **keys)
        for s in [
            "original_positive",
            "retained_IDs_observed_nonnegative",
            "all_observed_nonnegative",
        ]
    ]
    check("D5", g + " " + yr, vs, [f"{k['index']:.3f}" for k in subset])
cpi = read_summary(root / "results/prices", "cpi_sensitivity_summary")
for sample, g, *vs in rows(51):
    k = one(cpi, sample=sample.lower(), industry=g, period=2022, outcome="ticket")
    check(
        "D8", sample + " " + g, vs, [f"{k.nominal_index:.3f}", f"{k.cpi_adjusted_index:.3f}", ci(k)]
    )
uc = read_summary(unc, "feasibility_uncertainty_selected")
for sample, g, *vs in rows(52):
    k = one(
        uc,
        sample={"Original": "original", "Matched": "passenger_matched"}[sample],
        industry=g,
        c=1.5,
        h=0.8,
    )
    check(
        "D9",
        sample + " " + g,
        vs,
        [
            f"{k.K_point} / {k.months}",
            f"{k.K_lower}–{k.K_upper}",
            f"{k.hmax_point:.2%}",
            f"{100 * k.hmax_lower:.2f}–{k.hmax_upper:.2%}",
        ],
    )
ra = audit("rent_monthly_field_audit")
qu = audit("rent_baseline_quantile_sensitivity")
for g, *vs in rows(53):
    k = one(ra, industry=g, airport="All airports")
    u = one(
        qu,
        industry=g,
        airport="All airports",
        reference_rent_rule="first_annual_rent",
        weighting="equal_ID_linear_interpolation",
    )
    check(
        "D10",
        g,
        vs,
        [
            k.missing_rent_rows,
            k.zero_rent_rows,
            f"{k.ids_with_multiple_rent_values} / {k.ids}",
            u.ids,
            f"{u.median_rent_sales_ratio:.4f}",
            f"{u.q75_rent_sales_ratio:.4f}",
        ],
    )
assert len(log) == sum(len(t.rows) - 1 for t in doc.tables)


save(log, "word_table_comparison")
summary = dict(
    word_sha256=hashlib.sha256(p.manuscript.read_bytes()).hexdigest(),
    table_count=len(set(l["table"] for l in log)),
    rows_compared=len(log),
    discrepancies=sum(not l["match"] for l in log),
    threshold_grid_rows=len(grid),
    stable_pax_classifications=len(comp),
    duty_free_ids_apr_sep_2020=thin.store_id.nunique(),
    baseline_only=len(A),
    extra_14_in_113=len(E & R),
    extra_14_in_115=len(E & D),
)
(p.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
for l in log:
    if not l["match"]:
        print(l)
if summary["discrepancies"]:
    raise SystemExit("Review discrepancies in word_table_comparison.csv")

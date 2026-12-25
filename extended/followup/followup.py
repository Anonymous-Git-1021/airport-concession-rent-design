"""Follow-up analyses: MAG, settlement horizon, linked IDs / closures, bootstrap, sales response."""
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------- hard-coded settings ----------------
C, FLOOR = 1.5, 0.80
WS = C * (1 - FLOOR) / (C - FLOOR)
MAX_GAP = 12                 # months allowed between predecessor and successor ID
BOOT_B, SEED = 999, 20261223
ELASTICITY = [0.0, -0.10, -0.20, -0.25, -0.30]
CATS = {"면세점업": "Duty-free", "식음료업": "F&B", "판매업": "Retail"}
# manuscript values, used only as a reproduction check
EXPECT = {"F&B": (23, 0.2725), "Retail": (25, 0.2002)}
OUT = Path("followup")
POST = [str(p) for p in pd.period_range("2020-01", "2022-05", freq="M")]
EPS = 1e-12

log_lines = []
def say(*a):
    s = " ".join(str(v) for v in a)
    print(s)
    log_lines.append(s)

def show(title, df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    say(f"\n## {title}\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# ---------------- data ----------------
p = pd.read_csv("data/analysis_panel.csv")
p["cat"] = p["industry"].map(CATS)
p["ym"] = p["year_month"].astype(str).str[:7]
p["sid"] = p["store_id"].astype(str)
for col in ["airport", "floor", "route", "zone"]:
    p[col] = p[col].fillna("NA")

# ---------------- estimators ----------------
def design(df):
    sid, ids = pd.factorize(df["sid"])
    cats = sorted(df["cat"].unique())
    moy = df["month"].to_numpy().astype(int)
    k = 11 + len(cats) * len(POST)
    X = np.zeros((len(df), k))
    rows = np.arange(len(df))
    X[rows[moy > 1], moy[moy > 1] - 2] = 1
    t = df["ym"].map({m: i for i, m in enumerate(POST)}).to_numpy()
    g = df["cat"].map({c: i for i, c in enumerate(cats)}).to_numpy()
    post = ~pd.isna(t)
    X[rows[post], 11 + g[post] * len(POST) + t[post].astype(int)] = 1
    D = np.zeros((len(df), len(ids)))
    D[rows, sid] = 1
    return X, D, cats

def log_fe(df, y):
    """Store FE + month-of-year + category x month indicators (2018-19 reference)."""
    X, D, cats = design(df)
    n = D.sum(0)[:, None]
    Xw = X - D @ ((D.T @ X) / n)
    yv = np.log(df[y].to_numpy(float))[:, None]
    yw = yv - D @ ((D.T @ yv) / n)
    used = np.abs(X).sum(0) > 0
    beta = np.full(X.shape[1], np.nan)
    beta[used] = np.linalg.lstsq(Xw[:, used], yw[:, 0], rcond=None)[0]
    return {c: np.exp(beta[11 + i * len(POST): 11 + (i + 1) * len(POST)]) for i, c in enumerate(cats)}

def ppml(df, y="sales", tol=1e-10, max_iter=20000):
    """Poisson FE by iterative proportional fitting; accepts zeros."""
    sid, ids = pd.factorize(df["sid"])
    cats = sorted(df["cat"].unique())
    moy = df["month"].to_numpy().astype(int) - 1
    t = df["ym"].map({m: i for i, m in enumerate(POST)}).to_numpy()
    g = df["cat"].map({c: i for i, c in enumerate(cats)}).to_numpy()
    ncell = len(cats) * len(POST)
    cell = np.where(pd.isna(t), ncell, g * len(POST) + np.nan_to_num(t.astype(float))).astype(int)
    yv = df[y].to_numpy(float).clip(min=0)
    a, d, b = np.ones(len(ids)), np.ones(12), np.ones(ncell + 1)
    ratio = lambda num, den: np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    sy_i, sy_m = np.bincount(sid, yv, len(ids)), np.bincount(moy, yv, 12)
    sy_c = np.bincount(cell, yv, ncell + 1)
    for it in range(max_iter):
        old = b.copy()
        a = ratio(sy_i, np.bincount(sid, d[moy] * b[cell], len(ids)))
        d = ratio(sy_m, np.bincount(moy, a[sid] * b[cell], 12))
        a, d = a * d[0], d / d[0]
        b = ratio(sy_c, np.bincount(cell, a[sid] * d[moy], ncell + 1))
        b[ncell] = 1.0
        if np.max(np.abs(b - old) / (1 + old)) < tol:
            break
    else:
        say("WARNING: PPML did not converge")
    seen = np.bincount(cell, minlength=ncell + 1)
    b = np.where(seen > 0, b, np.nan)
    return {c: b[i * len(POST): (i + 1) * len(POST)] for i, c in enumerate(cats)}

# ---------------- contract accounting ----------------
def months(x, n=None):
    x = x[~np.isnan(x)]
    out = {"fixed": int((x >= 1 / C - EPS).sum()),
           "sales_linked": int((x >= FLOOR - EPS).sum()),
           "ws": int((x >= FLOOR / C - EPS).sum()),
           "MAG_hR": int((x >= FLOOR / C - EPS).sum())}
    if n is not None:
        out["passenger"] = int(((n >= FLOOR - EPS) & (n <= C * x + EPS)).sum())
    return out

def payments(x):
    return {"Fixed": (1.0, 1 / x), "ws": (1 - WS + WS * x, (1 - WS) / x + WS),
            "MAG_hR": (max(FLOOR, x), max(FLOOR, x) / x)}

def path_row(scenario, paths):
    rows = []
    for c, x in paths.items():
        v = x[~np.isnan(x)]
        rows.append({"scenario": scenario, "category": c, "n_months": len(v),
                     **{f"K_{k}": val for k, val in months(v).items()},
                     "x_min": v.min() if len(v) else np.nan,
                     "x_mean": v.mean() if len(v) else np.nan})
    return rows

# ---------------- 0. reproduction check ----------------
orig = p[p["in_log"] == 1]
match = p[p["in_matched"] == 1]
say(f"original sample {len(orig):,} rows / {orig.sid.nunique()} IDs; "
    f"matched {len(match):,} rows / {match.sid.nunique()} IDs; w_s = {WS:.4f}")
x_o = log_fe(orig, "sales")
x_m = log_fe(match, "sales")
n_m = log_fe(match, "passengers")
ok = True
ref_path = Path("data/indices/original_monthly_hdfe_stress_indices.csv")
ref = pd.read_csv(ref_path)
ref["cat"] = ref["industry"].map(CATS)
for c, x in x_o.items():
    r = ref[ref["cat"] == c].set_index(ref[ref["cat"] == c]["ym"].astype(str).str[:7])["idx_sales"].reindex(POST)
    gap = np.nanmax(np.abs(x / r.to_numpy() - 1))
    say(f"  reference path {c}: max relative gap {gap:.2e}")
    ok &= bool(gap < 1e-6)
for c, (k, xmin) in EXPECT.items():
    got_k, got_min = months(x_m[c])["ws"], np.nanmin(x_m[c])
    say(f"  manuscript {c}: ws months {got_k} (expected {k}), x_min {got_min:.4f} (expected {xmin})")
    ok &= got_k == k and abs(got_min - xmin) < 6e-5
say("REPRODUCTION: " + ("PASS" if ok else "FAIL  <-- do not use the results below until resolved"))

# ---------------- 1. MAG ----------------
counts, low, total = [], [], []
for c, x in x_m.items():
    counts.append({"category": c, **months(x, n_m[c])})
    for rule, (a, b) in payments(np.nanmin(x)).items():
        low.append({"category": c, "rule": rule, "airport_per_100": 100 * a, "tenant_multiplier": b})
    for rule, (a, b) in payments(np.nanmean(x)).items():
        total.append({"category": c, "rule": rule, "airport_per_100": 100 * a, "tenant_multiplier": b})
show("1a. Months meeting both targets (matched sample)", pd.DataFrame(counts), "t1_mag_counts.csv")
show("1b. Lowest month", pd.DataFrame(low), "t1_mag_lowest.csv")
show("1c. Settlement on 29-month totals (equal-weight mean)", pd.DataFrame(total), "t1_mag_window.csv")

# ---------------- 2. settlement horizon ----------------
def window_pass(x, n, H):
    xb = np.convolve(x, np.ones(H) / H, "valid")
    nb = np.convolve(n, np.ones(H) / H, "valid")
    return {"windows": len(xb),
            "share_ws_or_MAG": np.mean(xb >= FLOOR / C - EPS),
            "share_fixed": np.mean(xb >= 1 / C - EPS),
            "share_sales_linked": np.mean(xb >= FLOOR - EPS),
            "share_passenger": np.mean((nb >= FLOOR - EPS) & (nb <= C * xb + EPS))}

rows = [{"category": c, "H": H, **window_pass(x, n_m[c], H)}
        for c, x in x_m.items() if not np.isnan(x).any() for H in range(1, len(POST) + 1)]
roll = pd.DataFrame(rows)
roll.to_csv(OUT / "t2_rolling_all_H.csv", index=False)
show("2a. Rolling settlement windows", roll[roll.H.isin([1, 3, 6, 12, 29])], "t2_rolling_selected.csv")
hstar = []
for c, g in roll.groupby("category"):
    for col in ["share_ws_or_MAG", "share_fixed", "share_sales_linked", "share_passenger"]:
        fail = g.loc[g[col] < 1 - EPS, "H"]
        h = 1 if fail.empty else int(fail.max()) + 1
        hstar.append({"category": c, "rule": col[6:], "H_star": h if h <= len(POST) else "none"})
show("2b. Shortest H from which every window passes", pd.DataFrame(hstar), "t2_hstar.csv")
periods = pd.PeriodIndex(POST, freq="M")
blocks = {"quarter": periods.asfreq("Q").astype(str),
          "half_year": np.array([f"{q.year}H{1 if q.month <= 6 else 2}" for q in periods]),
          "calendar_year": periods.year.astype(str)}
rows = []
for c, x in x_m.items():
    for name, lab in blocks.items():
        g = pd.DataFrame({"b": np.asarray(lab), "x": x}).groupby("b").x.mean()
        rows.append({"category": c, "block": name, "blocks": len(g),
                     "pass_ws": int((g >= FLOOR / C - EPS).sum()),
                     "pass_fixed": int((g >= 1 / C - EPS).sum())})
show("2c. Calendar settlement blocks (2022 blocks are partial)", pd.DataFrame(rows), "t2_blocks.csv")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, c in zip(axes, ["F&B", "Retail"]):
        g = roll[roll.category == c]
        for col, lab, ls in [("share_ws_or_MAG", "$w_s$ / MAG", "-"), ("share_fixed", "Fixed", "--"),
                             ("share_sales_linked", "Sales-linked", ":"), ("share_passenger", "Passenger-linked", "-.")]:
            ax.plot(g.H, g[col], ls=ls, color="black", label=lab)
        ax.set_title(c)
        ax.set_xlabel("Settlement window (months)")
    axes[0].set_ylabel("Share of rolling windows meeting both targets")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_settlement.{ext}", dpi=300)
except ImportError:
    say("matplotlib not installed: figure skipped")

# ---------------- 3. linked IDs and closures ----------------
def align_meta():
    m = pd.read_csv("data/selection/identity_metadata_anonymized.csv", dtype={"store_id": str})
    ids, panel = set(m.store_id), set(p.sid)
    if ids == panel:
        say("\nID mapping: identity metadata matches the panel directly")
        return m
    mp = pd.read_csv("data/id_map.csv", dtype=str)
    for a in mp.columns:
        for b in mp.columns:
            if a != b and ids <= set(mp[a]) and panel <= set(mp[b]):
                say(f"\nID mapping: identity metadata {a} -> panel {b} via id_map.csv")
                m["store_id"] = m.store_id.map(dict(zip(mp[a], mp[b])))
                return m
    raise SystemExit("Cannot map identity metadata IDs to the panel; check data/id_map.csv")

def link(max_gap):
    """Candidate renewals: same airport, category, name token, floor, route, zone; no overlapping months."""
    meta = META
    info = p.groupby("sid").agg(airport=("airport", "first"), cat=("cat", "first"), floor=("floor", "last"),
                                route=("route", "last"), zone=("zone", "last"),
                                first=("ym", "min"), last=("ym", "max")).reset_index()
    info = info.merge(meta[["store_id", "name_token"]], left_on="sid", right_on="store_id", how="left")
    mapping = {s: s for s in info.sid}
    keys = ["airport", "cat", "name_token", "floor", "route", "zone"]
    ordinal = lambda s: pd.Period(s, "M").ordinal
    for _, g in info.dropna(subset=["name_token"]).groupby(keys):
        chains = []  # [root_id, last_month]
        for r in g.sort_values(["first", "sid"]).itertuples():
            fits = [ch for ch in chains
                    if 0 < ordinal(r.first) - ordinal(ch[1]) <= max_gap + 1]
            if fits:
                ch = max(fits, key=lambda z: z[1])
                mapping[r.sid], ch[1] = ch[0], r.last
            else:
                chains.append([r.sid, r.last])
    return mapping

def eligible(df):
    d = df[(df.sales > 0) & (df.transactions > 0)]
    both = set(d[d.year <= 2019].sid) & set(d[d.year >= 2020].sid)
    return d[d.sid.isin(both)]

def cohort(df):
    """Chains selling in Dec 2019; missing post months are added as zero sales."""
    ids = set(df[(df.ym == "2019-12") & (df.sales > 0)].sid)
    d = df[df.sid.isin(ids)].copy()
    first = d.drop_duplicates("sid").set_index("sid")["cat"]
    full = pd.MultiIndex.from_product([sorted(ids), POST], names=["sid", "ym"])
    miss = full.difference(pd.MultiIndex.from_frame(d[["sid", "ym"]])).to_frame(index=False)
    miss["cat"] = miss.sid.map(first)
    miss["month"] = miss.ym.str[5:].astype(int)
    miss["year"] = miss.ym.str[:4].astype(int)
    miss["sales"] = 0.0
    cols = ["sid", "ym", "cat", "month", "year", "sales"]
    return d[cols], pd.concat([d[cols], miss[cols]], ignore_index=True)

META = align_meta()
diag, scen = [], path_row("A. current: log FE, matched", x_m) + path_row("B. current: log FE, original", x_o)
for label, gap in [("unlinked", None), ("gap<=3", 3), (f"gap<={MAX_GAP}", MAX_GAP), ("gap<=36", 36)]:
    mapping = {s: s for s in p.sid.unique()} if gap is None else link(gap)
    q = p.assign(sid=p.sid.map(mapping))
    # two IDs never share a month within a chain, so no rows need to be summed
    assert not q.duplicated(["sid", "ym"]).any()
    e = eligible(q)
    base = e[e.year <= 2019].groupby(["cat", "sid"]).size()
    for c in CATS.values():
        s = e[e.cat == c]
        diag.append({"rule": label, "category": c, "chains_all": q[q.cat == c].sid.nunique(),
                     "eligible": s.sid.nunique(), "rows": len(s),
                     "median_baseline_months": base.get(c, pd.Series(dtype=float)).median()})
    if gap == MAX_GAP:
        linked = q
        pd.DataFrame([(k, v) for k, v in mapping.items() if k != v],
                     columns=["successor_id", "chain_root_id"]).to_csv(OUT / "linked_ids_REVIEW.csv", index=False)
show("3a. Linking diagnostic (verify linked_ids_REVIEW.csv by hand)", pd.DataFrame(diag), "t3_link_diag.csv")
scen += path_row("C. linked IDs: log FE", log_fe(eligible(linked), "sales"))
for label, frame in [("unlinked", p), ("linked", linked)]:
    seen, filled = cohort(frame)
    say(f"cohort ({label}): {seen.sid.nunique()} IDs, {len(filled) - len(seen):,} zero-filled store-months, "
        f"{int((seen.sales < 0).sum())} negative records set to zero")
    scen += path_row(f"D. {label} cohort: PPML, observed only", ppml(seen))
    scen += path_row(f"E. {label} cohort: PPML, gaps = 0", ppml(filled))
show("3b. Monthly paths under alternative samples", pd.DataFrame(scen), "t3_scenarios.csv")

# ---------------- 4. store-cluster bootstrap ----------------
rng = np.random.default_rng(SEED)
groups = {s: g for s, g in match.groupby("sid")}
by_cat = match.drop_duplicates("sid").groupby("cat")["sid"].apply(lambda s: s.to_numpy())
draws = []
say(f"\nbootstrap: {BOOT_B} draws of store IDs, stratified by category ...")
for b in range(BOOT_B):
    parts = []
    for c, ids in by_cat.items():
        for j, s in enumerate(rng.choice(ids, len(ids), replace=True)):
            parts.append(groups[s].assign(sid=f"{c}_{j}"))
    for c, x in log_fe(pd.concat(parts, ignore_index=True), "sales").items():
        if not np.isnan(x).any():
            draws.append({"category": c, "K_ws": months(x)["ws"], "K_fixed": months(x)["fixed"],
                          "x_min": x.min(), "x_mean": x.mean()})
d = pd.DataFrame(draws)
rows = []
for c, g in d.groupby("category"):
    for v in ["K_ws", "K_fixed", "x_min", "x_mean"]:
        lo, med, hi = g[v].quantile([0.025, 0.5, 0.975])
        rows.append({"category": c, "statistic": v, "p2.5": lo, "median": med, "p97.5": hi,
                     "valid_draws": len(g)})
show("4. Pointwise percentile intervals (all 29 months identified)", pd.DataFrame(rows), "t4_bootstrap.csv")

# ---------------- 5. sales-response scenarios ----------------
rows = []
for e in ELASTICITY:
    thr = FLOOR / C / (1 + e * WS)
    for c, x in x_m.items():
        rows.append({"e": e, "category": c, "threshold_x": thr,
                     "K_ws": int((x >= thr - EPS).sum()), "K_fixed": months(x)["fixed"]})
show("5. Sales response x(w) = x(1 + e*w)", pd.DataFrame(rows), "t5_response.csv")

(OUT / "summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
print("\nDone. See followup/summary.txt")

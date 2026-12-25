"""Airport-specific paths, settlement-window uncertainty and store-level compatibility."""
from pathlib import Path
import numpy as np
import pandas as pd

# same data loading, settings and estimators as the first follow-up
src = Path("followup/followup.py").read_text(encoding="utf-8")
exec(src.split("# ---------------- contract accounting")[0])
OUT = Path("followup3")
log_lines.clear()
THR = FLOOR / C
match = p[p["in_matched"] == 1].copy()

def K(x, thr):
    return int((x[~np.isnan(x)] >= thr - EPS).sum())

def K_pax(x, n):
    ok = ~np.isnan(x) & ~np.isnan(n)
    return int(((n[ok] >= FLOOR - EPS) & (n[ok] <= C * x[ok] + EPS)).sum())

def h_star(x):
    """Shortest H from which every rolling window passes (NaN if none)."""
    if np.isnan(x).any():
        return np.nan
    fail = [H for H in range(1, len(x) + 1)
            if (np.convolve(x, np.ones(H) / H, "valid") < THR - EPS).any()]
    h = max(fail) + 1 if fail else 1
    return h if h <= len(x) else np.nan

def eligible(df):
    both = set(df[df.year <= 2019].sid) & set(df[df.year >= 2020].sid)
    return df[df.sid.isin(both)]

# ---------------- F. airport-specific paths ----------------
rows = []
for a in sorted(match.airport.unique()):
    d = eligible(match[match.airport == a])
    xs, ns = log_fe(d, "sales"), log_fe(d, "passengers")
    for c, x in xs.items():
        ok = x[~np.isnan(x)]
        rows.append({"airport": a, "category": c, "IDs": d[d.cat == c].sid.nunique(),
                     "months": len(ok), "K_ws": K(x, THR), "K_fixed": K(x, 1 / C),
                     "K_sales": K(x, FLOOR), "K_pax": K_pax(x, ns[c]),
                     "x_mean": ok.mean(), "x_min": ok.min(), "H_star": h_star(x)})
show("F. Airport-specific log FE paths (targets c=1.5, h=0.8)", pd.DataFrame(rows), "f_airport.csv")

# ---------------- G. uncertainty of settlement and passenger results ----------------
rng = np.random.default_rng(SEED)     # same seed and draw order as followup.py
groups = {s: g for s, g in match.groupby("sid")}
by_cat = match.drop_duplicates("sid").groupby("cat")["sid"].apply(lambda s: s.to_numpy())
draws = []
say(f"\nbootstrap: {BOOT_B} draws of store IDs ...")
for b in range(BOOT_B):
    parts = [groups[s].assign(sid=f"{c}_{j}") for c, ids in by_cat.items()
             for j, s in enumerate(rng.choice(ids, len(ids), replace=True))]
    d = pd.concat(parts, ignore_index=True)
    xs, ns = log_fe(d, "sales"), log_fe(d, "passengers")
    for c in ["F&B", "Retail"]:
        x = xs[c]
        if np.isnan(x).any():
            continue
        h = h_star(x)
        draws.append({"category": c, "K_ws": K(x, THR), "K_pax": K_pax(x, ns[c]),
                      "gain_vs_fixed": K(x, THR) - K(x, 1 / C),
                      "H_star": len(x) + 1 if np.isnan(h) else h})
dr = pd.DataFrame(draws)
rows = []
for c, g in dr.groupby("category"):
    for v in ["K_ws", "K_pax", "gain_vs_fixed", "H_star"]:
        lo, med, hi = g[v].quantile([0.025, 0.5, 0.975])
        rows.append({"category": c, "statistic": v, "p2.5": lo, "median": med, "p97.5": hi, "draws": len(g)})
show("G1. Pointwise percentile intervals (H_star=30 means no window length passes)",
     pd.DataFrame(rows), "g1_intervals.csv")
show("G2. Share of draws in which every window of length >= H passes",
     pd.DataFrame([{"category": c, **{f"H<={H}": (g.H_star <= H).mean() for H in (3, 6, 7, 12, 29)}}
                   for c, g in dr.groupby("category")]), "g2_hstar_share.csv")

# ---------------- H. store-level compatibility (no fixed effects, not seasonally adjusted) ----------------
pax = pd.read_csv("data/traffic/passenger_monthly_2018_2022.csv")
p0 = pax[pax.year <= 2019].groupby(["airport", "route"]).passengers.mean().rename("P0")
s0 = match[match.year <= 2019].groupby("sid").sales.mean().rename("S0")
d = match[match.year >= 2020].join(s0, on="sid", how="inner").join(p0, on=["airport", "route"])
assert d.P0.notna().all(), "passenger reference missing for some airport-route"
d["x"] = d.sales / d.S0
d["n"] = d.passengers / d.P0
d["ws"] = d.x >= THR - EPS
d["fixed"] = d.x >= 1 / C - EPS
d["sales_linked"] = d.x >= FLOOR - EPS
d["passenger"] = (d.n >= FLOOR - EPS) & (d.n <= C * d.x + EPS)
FORMS = ["ws", "fixed", "sales_linked", "passenger"]
rows, dist = [], []
for c, g in d.groupby("cat"):
    w = g.annual_rent.fillna(0).to_numpy()
    for f in FORMS:
        per = g.groupby("sid")[f].mean()
        rows.append({"category": c, "form": f, "IDs": len(per), "store_months": len(g),
                     "share_months": g[f].mean(),
                     "share_rent_weighted": np.average(g[f], weights=w) if w.sum() > 0 else np.nan})
        dist.append({"category": c, "form": f, "p25": per.quantile(.25), "median": per.median(),
                     "p75": per.quantile(.75), "IDs_all_months": (per >= 1 - EPS).mean()})
show("H1. Share of store-months meeting both targets", pd.DataFrame(rows), "h1_store_months.csv")
show("H2. Distribution across stores of the share of recorded months met", pd.DataFrame(dist), "h2_store_dist.csv")

per_q = pd.PeriodIndex(d.ym, freq="M")
d["quarter"] = per_q.asfreq("Q").astype(str)
d["half_year"] = [f"{y}H{1 if m <= 6 else 2}" for y, m in zip(per_q.year, per_q.month)]
d["year_block"] = per_q.year.astype(str)
rows = []
for block in ["quarter", "half_year", "year_block"]:
    g = d.groupby(["cat", "sid", block]).x.mean().reset_index()
    for c, z in g.groupby("cat"):
        rows.append({"category": c, "block": block, "store_blocks": len(z),
                     "share_ws": (z.x >= THR - EPS).mean(), "share_fixed": (z.x >= 1 / C - EPS).mean()})
show("H3. Store-level calendar settlement blocks (recorded months)", pd.DataFrame(rows), "h3_store_blocks.csv")

(OUT / "summary3.txt").write_text("\n".join(log_lines), encoding="utf-8")
print("\nDone. See followup3/summary3.txt")

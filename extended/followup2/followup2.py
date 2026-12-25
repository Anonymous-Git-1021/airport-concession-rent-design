"""Gap anatomy, bracketing scenarios and robustness checks."""
from pathlib import Path
import numpy as np
import pandas as pd

# reuse data loading and estimators of the first follow-up (identical definitions)
src = Path("followup/followup.py").read_text(encoding="utf-8")
exec(src.split("# ---------------- contract accounting")[0])
OUT = Path("followup2")
log_lines.clear()
THR = FLOOR / C
FULL_POST = list(POST)

def K(x, thr):
    return int((x[~np.isnan(x)] >= thr - 1e-12).sum())

def summary(label, paths):
    return [{"scenario": label, "category": c, "months": int((~np.isnan(x)).sum()),
             "K_ws": K(x, THR), "K_fixed": K(x, 1 / C),
             "x_mean": np.nanmean(x), "x_min": np.nanmin(x)} for c, x in paths.items()]

# ---------------- linked cohort ----------------
link = pd.read_csv("followup/linked_ids_REVIEW.csv", dtype=str)
mapping = dict(zip(link.successor_id, link.chain_root_id))
q = p.assign(sid=p.sid.map(lambda s: mapping.get(s, s)))
ids = sorted(set(q[(q.ym == "2019-12") & (q.sales > 0)].sid))
obs = q[q.sid.isin(ids)].copy()
meta = pd.read_csv("data/selection/identity_metadata_anonymized.csv", dtype={"store_id": str})
meta["sid"] = meta.store_id.map(lambda s: mapping.get(s, s))
lease_end = meta.groupby("sid")["lease_end_max"].max()
info = obs.sort_values("ym").groupby("sid")[["cat", "airport", "route"]].last()
last_obs = obs.groupby("sid").ym.max()

full = pd.MultiIndex.from_product([ids, FULL_POST], names=["sid", "ym"])
gaps = full.difference(pd.MultiIndex.from_frame(obs[["sid", "ym"]])).to_frame(index=False)
gaps = gaps.join(info, on="sid")

pax = pd.read_csv("data/traffic/passenger_monthly_2018_2022.csv")
pax["ym"] = pax.year_month.astype(str).str[:7]
closed_route = set(map(tuple, pax.loc[pax.passengers == 0, ["airport", "route", "ym"]].to_numpy()))

def classify(r):
    if (r.airport, r.route, r.ym) in closed_route:
        return "1 route with zero reported traffic"
    if r.ym < last_obs[r.sid]:
        return "2 interruption (store records resume)"
    end = lease_end.get(r.sid, np.nan)
    if pd.isna(end):
        return "5 after last record, lease end unknown"
    end_ym = f"{int(end) // 10000:04d}-{int(end) // 100 % 100:02d}"
    return "3 after recorded lease end" if r.ym > end_ym else "4 after last record, within lease"

gaps["type"] = gaps.apply(classify, axis=1)
tab = gaps.groupby(["type", "cat"]).size().unstack(fill_value=0).reset_index()
show("A1. Anatomy of missing cohort store-months", tab, "a1_gap_types.csv")

ex = last_obs[last_obs < FULL_POST[-1]].rename("last_record").to_frame().join(info)
ex["period"] = ex.last_record.map(lambda m: m if m < "2020" else f"{m[:4]}H{1 if int(m[5:7]) <= 6 else 2}")
ex.loc[ex.last_record < "2020", "period"] = "2019-12"
show("A2. Last recorded month of cohort IDs that stop",
     ex.groupby(["period", "cat"]).size().unstack(fill_value=0).reset_index(), "a2_exit_timing.csv")

g = gaps.groupby(["airport", "ym"]).size()
n = obs.groupby("sid").airport.last().value_counts()
share = (g / g.index.get_level_values(0).map(n)).unstack(0).reindex(FULL_POST).fillna(0)
share.to_csv(OUT / "a3_missing_share_by_airport_month.csv", encoding="utf-8-sig")
show("A3. Largest one-month rise in missing share (screen for data breaks)",
     pd.DataFrame([{"airport": a, "month": share[a].diff().idxmax(), "rise": share[a].diff().max()}
                   for a in share]), "a3_breaks.csv")

# ---------------- B. bracketing scenarios (all reported, fixed in advance) ----------------
def with_zeros(rows):
    z = rows[["sid", "ym", "cat"]].copy()
    z["month"] = z.ym.str[5:].astype(int)
    z["year"] = z.ym.str[:4].astype(int)
    z["sales"] = 0.0
    cols = ["sid", "ym", "cat", "month", "year", "sales"]
    return pd.concat([obs[cols], z[cols]], ignore_index=True)

t = gaps["type"].str[0]
scen = {"B0 observed months only": gaps[t == "x"],
        "B1 zeros: interruptions": gaps[t == "2"],
        "B2 zeros: + route closure": gaps[t.isin(["1", "2"])],
        "B3 zeros: + stops within lease": gaps[t.isin(["1", "2", "4"])],
        "B4 zeros: + lease end unknown": gaps[t.isin(["1", "2", "4", "5"])],
        "B5 zeros: all gaps": gaps}
paths, rows = {}, []
for label, z in scen.items():
    paths[label] = ppml(with_zeros(z))
    for r in summary(label, paths[label]):
        rows.append({**r, "zero_store_months": int((z["cat"] == r["category"]).sum())})
show("B. Bracketing scenarios, linked December 2019 cohort, PPML", pd.DataFrame(rows), "b_scenarios.csv")

# ---------------- C. targets other than 0.533 ----------------
match = p[p["in_matched"] == 1]
main = log_fe(match, "sales")
grid = []
for label, pp in [("main log FE", main), ("B0", paths["B0 observed months only"]),
                  ("B3", paths["B3 zeros: + stops within lease"]), ("B5", paths["B5 zeros: all gaps"])]:
    for thr in [0.30, 0.40, 0.50, THR, 0.60, 0.70, 0.80]:
        grid.append({"path": label, "h_over_c": thr, **{c: K(x, thr) for c, x in pp.items()}})
show("C. ws-compatible months by threshold h/c", pd.DataFrame(grid), "c_threshold_grid.csv")

# ---------------- D. robustness of the main path ----------------
def refit(df):
    both = set(df[df.year <= 2019].sid) & set(df[df.year >= 2020].sid)
    return log_fe(df[df.sid.isin(both)], "sales")

rows = summary("D0 main", main)
rows += summary("D1 baseline 2019 only", refit(match[match.year != 2018]))
rows += summary("D2 baseline 2018 only", refit(match[match.year != 2019]))
cpi = pd.read_csv("data/cpi/korea_cpi_monthly_201801_202205_ECOS.csv")
cpi = cpi.set_index(cpi.month.astype(str).str[:7])["cpi_all_items_2020_100"]
base_cpi = cpi[cpi.index < "2020"].mean()
real = match.assign(sales=match.sales / (match.ym.map(cpi) / base_cpi))
assert real.sales.notna().all()
rows += summary("D3 CPI-deflated sales", log_fe(real, "sales"))
for a in sorted(match.airport.unique()):
    rest = match[match.airport != a]
    if len(rest):
        rows += summary(f"D4 without {a}", refit(rest))
show("D. Robustness", pd.DataFrame(rows), "d_robustness.csv")

loo = []
for s, c in match.drop_duplicates("sid")[["sid", "cat"]].to_numpy():
    x = log_fe(match[match.sid != s], "sales")[c]
    if not np.isnan(x).any():
        loo.append({"category": c, "K_ws": K(x, THR), "K_fixed": K(x, 1 / C), "x_min": x.min()})
show("D5. Leave-one-ID-out range (own category)",
     pd.DataFrame(loo).groupby("category").agg(["min", "max"]).pipe(
         lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index(),
     "d5_leave_one_out.csv")

# ---------------- E. normal-period placebo: 2019 against 2018 ----------------
POST = [f"2019-{m:02d}" for m in range(1, 13)]
pre = match[match.year <= 2019]
both = set(pre[pre.year == 2018].sid) & set(pre[pre.year == 2019].sid)
pl = log_fe(pre[pre.sid.isin(both)], "sales")
show(f"E. Placebo 2019 vs 2018 ({len(both)} IDs, months out of 12)",
     pd.DataFrame([{"category": c, "K_ws": K(x, THR), "K_fixed": K(x, 1 / C),
                    "K_sales_linked": K(x, FLOOR), "x_min": np.nanmin(x), "x_mean": np.nanmean(x)}
                   for c, x in pl.items()]), "e_placebo.csv")

(OUT / "summary2.txt").write_text("\n".join(log_lines), encoding="utf-8")
print("\nDone. See followup2/summary2.txt")

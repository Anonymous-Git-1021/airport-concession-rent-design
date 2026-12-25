"""followup5: (1) monthly PPML counts, (2) cohort S2->S3 decomposition, (3) rent-field diagnostics.
Run from the project root: python3 followup5.py   (writes only to followup5/)"""
from pathlib import Path
import numpy as np
import pandas as pd

C, H = 1.5, 0.80
THR, EPS = H / C, 1e-12
OUT = Path("followup5"); OUT.mkdir(exist_ok=True)
POST = [str(m) for m in pd.period_range("2020-01", "2022-05", freq="M")]
CATS = {"면세점업": "Duty-free", "식음료업": "F&B", "판매업": "Retail"}
LOG = []
def say(*a):
    s = " ".join(map(str, a)); print(s); LOG.append(s)
def show(title, df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    say(f"\n## {title}\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

p = pd.read_csv("data/analysis_panel.csv")
p["cat"] = p.industry.map(CATS)
p["ym"] = p.year_month.astype(str).str[:7]
p["sid"] = p.store_id.astype(str)
for c in ["airport", "route"]:
    p[c] = p[c].fillna("NA")

# ---- estimators (same definitions as followup/followup.py) ----
def log_fe(df, y="sales"):
    sid, ids = pd.factorize(df.sid)
    cats = sorted(df.cat.unique())
    moy = df.month.to_numpy().astype(int)
    X = np.zeros((len(df), 11 + len(cats) * len(POST))); r = np.arange(len(df))
    X[r[moy > 1], moy[moy > 1] - 2] = 1
    t = df.ym.map({m: i for i, m in enumerate(POST)}).to_numpy()
    g = df.cat.map({c: i for i, c in enumerate(cats)}).to_numpy()
    post = ~pd.isna(t)
    X[r[post], 11 + g[post] * len(POST) + t[post].astype(int)] = 1
    D = np.zeros((len(df), len(ids))); D[r, sid] = 1
    n = D.sum(0)[:, None]
    Xw = X - D @ ((D.T @ X) / n)
    yv = np.log(df[y].to_numpy(float))[:, None]
    yw = yv - D @ ((D.T @ yv) / n)
    used = np.abs(X).sum(0) > 0
    beta = np.full(X.shape[1], np.nan)
    beta[used] = np.linalg.lstsq(Xw[:, used], yw[:, 0], rcond=None)[0]
    return {c: np.exp(beta[11 + i * len(POST): 11 + (i + 1) * len(POST)]) for i, c in enumerate(cats)}

def ppml(df, y="sales", tol=1e-10, max_iter=20000):
    """Returns (paths, store effects by sid, month effects)."""
    sid, ids = pd.factorize(df.sid)
    cats = sorted(df.cat.unique())
    moy = df.month.to_numpy().astype(int) - 1
    t = df.ym.map({m: i for i, m in enumerate(POST)}).to_numpy()
    g = df.cat.map({c: i for i, c in enumerate(cats)}).to_numpy()
    ncell = len(cats) * len(POST)
    cell = np.where(pd.isna(t), ncell, g * len(POST) + np.nan_to_num(t.astype(float))).astype(int)
    yv = df[y].to_numpy(float).clip(min=0)
    a, d, b = np.ones(len(ids)), np.ones(12), np.ones(ncell + 1)
    ratio = lambda num, den: np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    sy_i, sy_m = np.bincount(sid, yv, len(ids)), np.bincount(moy, yv, 12)
    sy_c = np.bincount(cell, yv, ncell + 1)
    for _ in range(max_iter):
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
    b = np.where(np.bincount(cell, minlength=ncell + 1) > 0, b, np.nan)
    paths = {c: b[i * len(POST): (i + 1) * len(POST)] for i, c in enumerate(cats)}
    return paths, pd.Series(a, index=ids), d

def counts(x, n=None):
    ok = ~np.isnan(x); v = x[ok]
    out = {"months": len(v), "K_ws_MAG": int((v >= THR - EPS).sum()),
           "K_fixed": int((v >= 1 / C - EPS).sum()), "K_sales": int((v >= H - EPS).sum())}
    if n is not None:
        out["K_pax"] = int(((n[ok] >= H - EPS) & (n[ok] <= C * v + EPS)).sum())
    out.update(x_mean=v.mean() if len(v) else np.nan, x_min=v.min() if len(v) else np.nan)
    return out

def eligible(d):
    both = set(d[d.year <= 2019].sid) & set(d[d.year >= 2020].sid)
    return d[d.sid.isin(both)]

# ================= 1. alternative estimators, monthly =================
match, pos = p[p.in_matched == 1], p[p.in_log == 1]
rows, monthly = [], []
def add(label, paths, n=None):
    for c, x in paths.items():
        rows.append({"estimator": label, "category": c, **counts(x, None if n is None else n[c])})
        monthly.extend({"estimator": label, "category": c, "ym": m, "x": v} for m, v in zip(POST, x))

n_log = log_fe(match, "passengers")
add("log FE, matched (main)", log_fe(match), n_log)
for c, k in {"F&B": 23, "Retail": 25}.items():
    got = [r for r in rows if r["category"] == c][0]["K_ws_MAG"]
    say(f"reproduction {c}: {got} (expected {k}) {'PASS' if got == k else 'FAIL'}")
add("PPML, matched", ppml(match)[0], ppml(match, "passengers")[0])
add("PPML, POS sample", ppml(pos)[0])
add("PPML, all IDs (negatives set to 0)", ppml(p)[0])
ref = match[match.year <= 2019].groupby("sid").sales.mean()
s = match[(match.year >= 2020) & match.sid.isin(ref.index)]
s = s.assign(ref=s.sid.map(ref)).groupby(["cat", "ym"])[["sales", "ref"]].sum()
add("Ratio of sums, paired IDs (no season adj.)",
    {c: (s.loc[c].sales / s.loc[c].ref).reindex(POST).to_numpy() for c in s.index.levels[0]})
show("1. Compatible months by estimator", pd.DataFrame(rows), "1_estimators.csv")
pd.DataFrame(monthly).to_csv(OUT / "1_monthly_paths.csv", index=False, encoding="utf-8-sig")

# ================= 2. cohort: why retail goes 23 -> 24 =================
lk = pd.read_csv("followup/linked_ids_REVIEW.csv", dtype=str)
mp = dict(zip(lk.successor_id, lk.chain_root_id))
q = p.assign(sid=p.sid.map(lambda v: mp.get(v, v)))
ids = sorted(set(q[(q.ym == "2019-12") & (q.sales > 0)].sid))
obs = q[q.sid.isin(ids)]
meta = pd.read_csv("data/selection/identity_metadata_anonymized.csv", dtype={"store_id": str})
meta["sid"] = meta.store_id.map(lambda v: mp.get(v, v))
lease = meta.groupby("sid").lease_end_max.max()
info = obs.sort_values("ym").groupby("sid")[["cat", "airport", "route"]].last()
last = obs.groupby("sid").ym.max()
gaps = pd.MultiIndex.from_product([ids, POST], names=["sid", "ym"]).difference(
    pd.MultiIndex.from_frame(obs[["sid", "ym"]])).to_frame(index=False).join(info, on="sid")
pax = pd.read_csv("data/traffic/passenger_monthly_2018_2022.csv")
pax["ym"] = pax.year_month.astype(str).str[:7]
closed = set(map(tuple, pax.loc[pax.passengers == 0, ["airport", "route", "ym"]].to_numpy()))
def kind(r):
    if (r.airport, r.route, r.ym) in closed: return "route"
    if r.ym < last[r.sid]: return "interruption"
    end = lease.get(r.sid, np.nan)
    if pd.isna(end): return "unknown"
    return "expired" if r.ym > f"{int(end)//10000:04d}-{int(end)//100%100:02d}" else "within"
gaps["type"] = [kind(r) for r in gaps.itertuples()]
COLS = ["sid", "ym", "cat", "month", "year", "sales"]
def frame(types):
    z = gaps[gaps.type.isin(types)][["sid", "ym", "cat"]].copy()
    z["month"], z["year"], z["sales"] = z.ym.str[5:].astype(int), z.ym.str[:4].astype(int), 0.0
    return pd.concat([obs[COLS], z[COLS]], ignore_index=True)
SC = {"S0": [], "S1": ["interruption"], "S2": ["interruption", "route"],
      "S3": ["interruption", "route", "within", "unknown"],
      "S4": ["interruption", "route", "within", "unknown", "expired"]}
frames = {k: frame(v) for k, v in SC.items()}
fit = {k: ppml(f) for k, f in frames.items()}
pre = obs[obs.year <= 2019]
_, a0, d0 = ppml(pre)
rows = []
for k, f in frames.items():
    post = f[f.year >= 2020]
    g = post.assign(e=post.sid.map(a0).to_numpy() * d0[post.month.to_numpy() - 1]
                    ).groupby(["cat", "ym"])[["sales", "e"]].agg({"sales": lambda v: v.clip(lower=0).sum(), "e": "sum"})
    assert post.sid.isin(a0.index).all()
    for c in fit[k][0]:
        fixed_ref = (g.loc[c].sales / g.loc[c].e).reindex(POST).to_numpy()
        for label, x in [("joint PPML (manuscript)", fit[k][0][c]), ("reference fixed on 2018-19", fixed_ref)]:
            r = counts(x)
            rows.append({"scenario": k, "reference": label, "category": c, **r})
show("2a. Cohort counts: joint vs pre-period reference", pd.DataFrame(rows), "2a_cohort.csv")

def denom(f, a, d):
    f = f[(f.cat == "Retail") & (f.year >= 2020)]
    return pd.Series(f.sid.map(a).to_numpy() * d[f.month.to_numpy() - 1], index=f.ym).groupby(level=0).sum().reindex(POST)
(pa2, a2, d2), (pa3, a3, d3) = fit["S2"], fit["S3"]
f2, f3 = frames["S2"], frames["S3"]
dec = pd.DataFrame({"ym": POST, "x_S2": pa2["Retail"], "x_S3": pa3["Retail"]})
base, s1, s2_, s3_ = denom(f2, a2, d2), denom(f3, a2, d2), denom(f3, a3, d2), denom(f3, a3, d3)
# log(x_S3/x_S2) = sum of the three terms (sales in the numerator are unchanged by added zeros)
dec["added_zero_rows"] = -np.log(s1 / base).to_numpy()
dec["store_effects"] = -np.log(s2_ / s1).to_numpy()
dec["month_effects"] = -np.log(s3_ / s2_).to_numpy()
dec["residual"] = np.log(dec.x_S3 / dec.x_S2) - dec[["added_zero_rows", "store_effects", "month_effects"]].sum(axis=1)
dec["status"] = np.select([(dec.x_S2 < THR) & (dec.x_S3 >= THR), (dec.x_S2 >= THR) & (dec.x_S3 < THR)],
                          ["enters", "leaves"], "")
dec.to_csv(OUT / "2b_retail_S2_S3.csv", index=False)
show("2b. Retail months that cross h/c between S2 and S3", dec[dec.status != ""], "2b_crossing.csv")
show("2c. Mean log contribution over 29 months",
     dec[["added_zero_rows", "store_effects", "month_effects", "residual"]].mean().rename("mean").reset_index(),
     "2c_mean.csv")

# ================= 3. rent field =================
y = p.groupby(["sid", "cat", "year"]).agg(months=("ym", "size"), sales=("sales", "mean"),
                                         rent=("annual_rent", "first"), nrent=("annual_rent", "nunique")).reset_index()
def pattern(g):
    if g.rent.fillna(0).eq(0).all(): return "always zero/missing"
    u = g[(g.months >= 6) & (g.rent > 0) & (g.sales > 0)]
    if len(u) < 3: return "too short to judge"
    cv = lambda v: v.std() / v.mean()
    if cv(u.rent) < 0.02: return "flat"
    if cv(u.rent / (12 * u.sales)) < 0.10: return "moves with same-year sales"
    return "changes, not proportional to sales"
pat = pd.DataFrame([{"category": g.cat.iloc[0], "pattern": pattern(g)} for _, g in y.groupby("sid")])
show("3a. Annual rent field over time (heuristic, IDs)",
     pat.groupby(["pattern", "category"]).size().unstack(fill_value=0).reset_index(), "3a_rent_pattern.csv")
raw = Path("data/raw/상업시설.xlsx")
if raw.exists():
    r = pd.read_excel(raw, sheet_name="Data")
    r = r[r["업종구분"].isin(CATS) & r["주간시작일자"].between(20180101, 20220531)]
    for col in ["구분", "입찰구분"]:
        show(f"3b. Raw column '{col}' (check locally before sharing)",
             r[col].fillna("(blank)").value_counts().head(40).rename_axis(col).reset_index(name="rows"),
             f"3b_{col}.csv")
    c = r.groupby("계약번호").agg(pos=("POS번호", "nunique"), rents=("년간임대비용", "nunique"),
                                 names=("상호명또는사용목적", "nunique"))
    show("3c. Per contract: POS units, rent values, store names (no identifiers)",
         c.describe().T.reset_index(), "3c_contracts.csv")
dd = Path("metadata/data_dictionary.csv")
if dd.exists():
    m = pd.read_csv(dd)
    show("3d. Rent entries in the data dictionary",
         m[m.variable.str.contains("rent", case=False)][["variable", "definition", "construction_or_source", "interpretation_limit"]],
         "3d_dictionary.csv")
(OUT / "summary5.txt").write_text("\n".join(LOG), encoding="utf-8")
print("\nDone. See followup5/summary5.txt")

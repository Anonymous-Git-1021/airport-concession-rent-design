"""Table 14: store-cluster bootstrap intervals by route segment."""
from pathlib import Path
import numpy as np
import pandas as pd

src = Path("followup/followup.py").read_text(encoding="utf-8")
exec(src.split("# ---------------- contract accounting")[0])
OUT = Path("followup4"); OUT.mkdir(exist_ok=True)
log_lines.clear()
THR = FLOOR / C
match = p[p["in_matched"] == 1]
# Table 14 values as printed: (w_s months, fixed months, months identified)
TABLE14 = {("국내선", "F&B"): (26, 22, 29), ("국내선", "Retail"): (27, 24, 29),
           ("국제선", "F&B"): (1, 1, 29), ("국제선", "Retail"): (2, 2, 17),
           ("국제선", "Duty-free"): (1, 1, 23)}

def stats(x):
    return {"K_ws": int((x >= THR - EPS).sum()), "K_fixed": int((x >= 1 / C - EPS).sum()),
            "gain": int((x >= THR - EPS).sum() - (x >= 1 / C - EPS).sum()),
            "x_mean": x.mean(), "x_min": x.min()}

rng = np.random.default_rng(SEED)
rows, ok = [], True
for route in ["국내선", "국제선"]:
    d = match[match.route == route]
    d = d[d.sid.isin(set(d[d.year <= 2019].sid) & set(d[d.year >= 2020].sid))]
    point = log_fe(d, "sales")       # joint estimation across categories, as in Table 14
    groups = {s: g for s, g in d.groupby("sid")}
    by_cat = {c: np.array(sorted(g.sid.unique())) for c, g in d.groupby("cat")}
    cells = [c for (r, c) in TABLE14 if r == route]
    draws = {c: [] for c in cells}
    for b in range(BOOT_B):
        s = pd.concat([groups[i].assign(sid=f"{c}_{j}") for c, ids in by_cat.items()
                       for j, i in enumerate(rng.choice(ids, len(ids), replace=True))], ignore_index=True)
        xs = log_fe(s, "sales")
        for c in cells:
            x = xs[c][~np.isnan(point[c])]
            if not np.isnan(x).any():    # keep draws that identify the same months
                draws[c].append(stats(x))
    for c in cells:
        est = stats(point[c][~np.isnan(point[c])])
        months = int((~np.isnan(point[c])).sum())
        same = (est["K_ws"], est["K_fixed"], months) == TABLE14[(route, c)]
        ok &= same
        say(f"{route} {c}: reproduction {'PASS' if same else 'FAIL'}; valid draws {len(draws[c])}/{BOOT_B}")
        dr = pd.DataFrame(draws[c])
        for k, v in est.items():
            lo, hi = (dr[k].quantile([0.025, 0.975]) if len(dr) else (np.nan, np.nan))
            rows.append({"segment": route, "category": c, "IDs": len(by_cat[c]), "months": months,
                         "statistic": k, "estimate": v, "p2.5": lo, "p97.5": hi, "valid_draws": len(dr)})
say("REPRODUCTION: " + ("PASS" if ok else "FAIL  <-- do not use the intervals until resolved"))
show("Table 14 intervals", pd.DataFrame(rows), "table14_intervals.csv")
(OUT / "summary4.txt").write_text("\n".join(log_lines), encoding="utf-8")

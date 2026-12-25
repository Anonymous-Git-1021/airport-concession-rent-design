"""Table G2: F&B store-level results by airport and route."""
from pathlib import Path
import pandas as pd
p = pd.read_csv("data/analysis_panel.csv")
m = p[(p.in_matched == 1) & (p.industry == "식음료업")]
s0 = m[m.year <= 2019].groupby("store_id").sales.mean()
t = pd.read_csv("data/traffic/passenger_monthly_2018_2022.csv")
p0 = t[t.year <= 2019].groupby(["airport", "route"]).passengers.mean().rename("P0")
d = m[m.year >= 2020].join(p0, on=["airport", "route"])
d["x"] = d.sales / d.store_id.map(s0)
d["n"] = d.passengers / d.P0
d = d.dropna(subset=["x"])
d["met"] = d.x >= 0.8 / 1.5
out = d.groupby(["airport", "route"]).agg(IDs=("store_id", "nunique"), store_months=("x", "size"),
    median_x=("x", "median"), median_n=("n", "median"), share_met=("met", "mean")).round(3)
Path("followup3").mkdir(exist_ok=True)
out.to_csv("followup3/g2_route_store_level.csv")

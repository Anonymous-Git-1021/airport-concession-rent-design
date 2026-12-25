import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/maps"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def read(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=220)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


grid = read("feasibility_map_grid.csv")
summ = read("path_summaries.csv")
for cat, slug in [
    ("Duty-free", "duty_free"),
    ("Food and beverage", "food_beverage"),
    ("Retail", "retail"),
]:
    rows = [r for r in grid if r["sample"] == "Passenger-matched sample" and r["industry"] == cat]
    cs = sorted({float(r["c"]) for r in rows})
    hs = sorted({float(r["h"]) for r in rows})
    lookup = {(float(r["c"]), float(r["h"])): int(r["feasible_months"]) for r in rows}
    vals = np.array([[lookup[c, h] for c in cs] for h in hs])
    fig, ax = plt.subplots(figsize=(7.2, 5.1))
    im = ax.pcolormesh(cs, hs, vals, shading="nearest", vmin=0, vmax=29)
    fig.colorbar(im, ax=ax, label="Feasible months out of 29 (not a probability)")
    mn = float(
        next(
            r["min_index"]
            for r in summ
            if r["sample"] == "Passenger-matched sample" and r["industry"] == cat
        )
    )
    ax.plot(
        cs, np.minimum(1, mn * np.array(cs)), linewidth=2, label="All-month feasibility boundary"
    )
    ax.scatter(
        [1.5], [0.8], marker="x", s=70, linewidths=2, label="Former illustration: c = 1.5, h = 0.8"
    )
    ax.set(
        xlim=(1, 3),
        ylim=(0, 1),
        xlabel="Tenant burden cap c (multiple of baseline rent/sales)",
        ylabel="Airport scheduled-payment floor h",
        title=f"{cat}: conditional feasibility map\nPassenger-matched sample, Jan 2020–May 2022",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    save(
        fig,
        {
            "food_beverage": "Figure_1_food_beverage",
            "retail": "Figure_2_retail",
            "duty_free": "Figure_3_duty_free",
        }[slug],
    )
rows = read("full_path_frontiers.csv")
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for cat in ["Duty-free", "Food and beverage", "Retail"]:
    for sample, ls in [("Passenger-matched sample", "-"), ("Original POS sample", "--")]:
        sub = [r for r in rows if r["sample"] == sample and r["industry"] == cat]
        ax.plot(
            [float(r["burden_cap_c"]) for r in sub],
            [float(r["all_month_max_payment_floor"]) for r in sub],
            linestyle=ls,
            label=f"{cat} / {'matched' if sample.startswith('Passenger') else 'original'}",
        )
ax.set(
    xlim=(1, 3),
    ylim=(0, 1),
    xlabel="Tenant burden cap c",
    ylabel="Largest payment floor compatible with all months",
    title="All-month feasibility frontiers\nUnfloored monthly stress paths; feasible at or below each curve",
)
ax.legend(fontsize=8, loc="upper left")
save(fig, "Figure_4_frontiers")

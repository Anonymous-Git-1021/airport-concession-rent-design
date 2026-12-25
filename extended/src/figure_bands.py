from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
b = pd.read_csv(R / "results/fe/all_monthly_simultaneous_bands.csv")
b = b[b["sample"] == "passenger_matched"]
plt.rcParams.update(
    {"font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9}
)
fig, ax = plt.subplots(1, 3, figsize=(8.1, 2.9), sharex=True, sharey=True)
c = np.linspace(1, 3, 201)
for a, g in zip(ax, ["Duty-free", "F&B", "Retail"]):
    v = b[b.industry == g]
    mn = v["index"].min()
    lo = v.plus_bonf_lower.min()
    hi = v.plus_bonf_upper.min()
    a.fill_between(
        c,
        np.minimum(1, c * lo),
        np.minimum(1, c * hi),
        color="#B9CBDA",
        alpha=0.8,
        label="Simultaneous sensitivity envelope",
    )
    a.plot(c, np.minimum(1, c * mn), color="#1E425E", lw=1.7, label="Fitted-path boundary")
    a.axhline(0.8, color="#555555", lw=0.7, ls="--")
    a.set_title(g)
    a.set_xlim(1, 3)
    a.set_ylim(0, 1.02)
    a.set_xticks([1, 1.5, 2, 2.5, 3])
    a.set_xlabel("Tenant-burden cap")
    a.grid(axis="y", alpha=0.2)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Maximum all-month payment floor")
ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], [f"{z}%" for z in [0, 20, 40, 60, 80, 100]])
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.015),
    ncol=2,
    frameon=False,
    fontsize=8,
)
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = R / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "Figure_5_uncertainty.png", dpi=250, bbox_inches="tight", facecolor="white")
fig.savefig(out / "Figure_5_uncertainty.pdf", bbox_inches="tight")
plt.close(fig)
print(out / "Figure_5_uncertainty.png")

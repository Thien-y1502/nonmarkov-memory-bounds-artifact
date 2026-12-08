import pathlib, re, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl")

per = pd.DataFrame(json.loads((DATA_DIR / "persystem.json").read_text(encoding="utf-8")))
p = per.pivot(index="set", columns="cls", values="td_all")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
a_val, b_val, c_val = p["Free-linear dM2"], p["CP dM2"], p["CP dM1"]
ax1.scatter(a_val, b_val, label=r"Linear vs CPTP ($d_M=2$)", color=OI["blue"], s=36, alpha=0.85, marker="o")
ax1.scatter(b_val, c_val, label=r"CPTP ($d_M=2$ vs $d_M=1$)", color=OI["vermilion"], s=36, alpha=0.85, marker="^")
lims = [min(a_val.min(), b_val.min(), c_val.min()) * 0.65, max(a_val.max(), b_val.max(), c_val.max()) * 2.2]
ax1.plot(lims, lims, "--", color=OI["grey"], lw=1.2)
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("Reference comparator error")
ax1.set_ylabel("Alternative realization error")
ax1.legend(frameon=False, loc="upper left", fontsize=8.8)
style_axes(ax1, grid="both")
ax1.text(0.02, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

vals = [a_val.values, b_val.values, c_val.values]
lbs = ["Linear\n$d_M=2$", "CPTP\n$d_M=2$", "CPTP\n$d_M=1$"]
cols = [OI["sky"], OI["green"], OI["vermilion"]]
for j, dat in enumerate(vals):
    ax2.scatter(np.full(len(dat), j) + np.linspace(-0.11, 0.11, len(dat)), dat, color=cols[j], s=28, alpha=0.75)
    ax2.scatter(j, np.median(dat), marker="_", color="black", s=260, lw=2.2, zorder=5,
                label="Median" if j == 0 else None)
ax2.set_yscale("log")
ax2.set_xticks(range(3), lbs)
ax2.set_ylabel("Trace-distance error (12 baths)")
ax2.legend(frameon=False, loc="upper left", fontsize=9.0)
style_axes(ax2, grid="both")
ax2.text(0.02, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
export_figure(fig, OUT_DIR, "fig7", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "persystem.json"], preset="springer_snjnl", dpi=600)

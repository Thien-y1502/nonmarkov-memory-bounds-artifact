import pathlib, re, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, place_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl")

era = pd.read_csv(DATA_DIR / "era.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
rng = np.random.default_rng(42)
for dm in [1, 2, 3, 4]:
    xv = era[era.dM == dm].era_td_all.replace(0, np.nan).dropna().values
    lo, md, hi = np.quantile(xv, [0.1, 0.5, 0.9])
    ax1.plot([dm, dm], [lo, hi], color=OI["blue"], lw=4.5, alpha=0.72, solid_capstyle="round",
             label="10th to 90th pct" if dm == 1 else None)
    ax1.scatter([dm], [md], color=OI["vermilion"], s=45, zorder=5, label="Median" if dm == 1 else None)
    yv = era[era.dM == dm].era_dF_max_all.values
    jit = rng.uniform(-0.14, 0.14, size=len(yv))
    ax2.scatter(np.full(len(yv), dm) + jit, np.clip(yv, 1e-10, None), s=12, alpha=0.45, color=OI["blue"], edgecolors="none")

ax1.set_yscale("log")
ax1.set_ylim(1e-9, 1.0)
ax1.set_xlabel(r"Memory index $d_M$")
ax1.set_ylabel("Mean trace-norm deviation")
ax1.set_title("10th to 90th percentiles and median")

ax2.set_yscale("log")
ax2.set_ylim(1e-10, 1e33)
ax2.axhline(2.0, color=OI["grey"], ls="--", lw=1.2)
ortho_callout(ax2, "Trace bound (2.0)", (2.2, 2.0), (1.75, 1e7), color=OI["grey"], fontsize=9.0)
ax2.set_xlabel(r"Memory index $d_M$")
ax2.set_ylabel(r"Max map error $\|\widehat{S}-S\|_F$")
ax2.set_title("Individual unconstrained ERA runs")
for a, lbl in [(ax1, "(a)"), (ax2, "(b)")]:
    a.set_xticks([1, 2, 3, 4])
    style_axes(a, grid="both")
    a.text(0.02, 1.05, lbl, transform=a.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
place_top_legend(fig, ncol=2, y=0.99, top_margin=0.77)
export_figure(fig, OUT_DIR, "fig5", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "era.csv"], preset="springer_snjnl", dpi=600)

import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, format_sci_tex, place_panel_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)

era = pd.read_csv(DATA_DIR / "era.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.15))
rng = np.random.default_rng(42)
Y_CAP = 1e10
outlier_pts = []

for dm in [1, 2, 3, 4]:
    xv = era[era.dM == dm].era_td_all.replace(0, np.nan).dropna().values
    lo, md, hi = np.quantile(xv, [0.1, 0.5, 0.9])
    ax1.plot([dm, dm], [lo, hi], color=OI["blue"], lw=4.2, alpha=0.72, solid_capstyle="round",
             label="10th to 90th percentiles" if dm == 1 else None)
    ax1.scatter([dm], [md], color=OI["vermilion"], s=42, zorder=5, label="Median" if dm == 1 else None)
    yv = era[era.dM == dm].era_dF_max_all.values
    jit = rng.uniform(-0.14, 0.14, size=len(yv))
    xs = np.full(len(yv), dm) + jit
    ys = np.clip(yv, 1e-10, None)
    in_mask = ys <= Y_CAP
    ax2.scatter(xs[in_mask], ys[in_mask], s=11, alpha=0.45, color=OI["blue"], edgecolors="none")
    if (~in_mask).any():
        for xo, yo in zip(xs[~in_mask], yv[~in_mask]):
            outlier_pts.append((float(xo), float(yo)))
            ax2.scatter([xo], [3.5e9], s=34, marker="^", color=OI["vermilion"], zorder=6, label="Off-scale outlier" if len(outlier_pts) == 1 else None)

ax1.set_yscale("log")
ax1.set_ylim(3e-10, 2.5)
ax1.set_xlabel(r"Memory index $d_M$")
ax1.set_ylabel("Mean trace-norm deviation")
ax1.set_title("(a) Percentiles and median", loc="left", pad=4, fontsize=9.8)

ax2.set_yscale("log")
ax2.set_ylim(3e-11, 2e10)
ax2.axhline(2.0, color=OI["grey"], ls="--", lw=1.2)
add_clean_lateral_callout(ax2, (2.35, 2.0), (2.15, 3e4), "Trace bound (2.0)", color=OI["slate"], side="left", shrinkB=5, fontsize=8.5)
if outlier_pts:
    xo_max, yo_max = max(outlier_pts, key=lambda t: t[1])
    add_clean_lateral_callout(
        ax2, (xo_max, 3.5e9), (3.15, 3.5e9),
        f"{len(outlier_pts)} run at {format_sci_tex(yo_max, sig=1)}",
        color=OI["vermilion"], side="left", shrinkB=5, fontsize=8.5,
    )
ax2.set_xlabel(r"Memory index $d_M$")
ax2.set_ylabel(r"Max map error $\|\widehat{S}-S\|_F$")
ax2.set_title("(b) Individual ERA runs", loc="left", pad=4, fontsize=9.8)
for a in (ax1, ax2):
    a.set_xticks([1, 2, 3, 4])
    a.set_xlim(0.55, 4.45)
    style_axes(a, grid="both")

fig.tight_layout()
place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=5.0, columnspacing=0.8, handlelength=1.3)
place_panel_top_legend(ax2, ncol=1, fontsize=8.5, pad=5.0, handlelength=1.3)
export_figure(fig, OUT_DIR, "fig5", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "era.csv"], preset="springer_snjnl", dpi=600)

import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

lr = pd.read_csv(DATA_DIR / "learned.csv")
x_lr = lr[lr.part == "offgrid"].groupby(["set", "dM"]).td_all.mean().reset_index()
piv = x_lr.pivot(index="set", columns="dM", values="td_all")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.05))
for idx_r, (_, row) in enumerate(piv.iterrows()):
    ax1.plot(row.index, row.values, color=OI["grey"], lw=0.75, alpha=0.40,
             label=f"Individual sets ($n={len(piv)}$)" if idx_r == 0 else None)
med = piv.median()
ax1.plot(med.index, med.values, "o-", lw=2.0, ms=5.6, color=OI["blue"], label="Across-set median")
ax1.set_ylabel("Mean trace distance")
ax1.set_xlabel(r"Memory register dimension $d_M$")
ax1.set_xticks([1, 2, 3, 4])
style_axes(ax1, grid="major")
ax1.set_title("(a)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

ref = piv[2]
ratio = piv.div(ref, axis=0)
for dm, col in [(1, OI["vermilion"]), (3, OI["green"]), (4, OI["blue"])]:
    dat = ratio[dm]
    jit = np.linspace(-0.10, 0.10, len(dat))
    ax2.scatter(np.full(len(dat), dm) + jit, dat, alpha=0.45, s=16, color=col, edgecolors="none")
    ax2.scatter(dm, dat.mean(), color="black", marker="_", s=240, lw=2.2, zorder=5,
                label="Group mean" if dm == 1 else None)
ax2.axhline(1.0, color=OI["grey"], ls="--", lw=1.2, label="Parity ($1.0$)")
ax2.set_ylabel(r"Error ratio relative to $d_M=2$")
ax2.set_xticks([1, 3, 4])
ax2.set_xlabel(r"Memory register dimension $d_M$")
style_axes(ax2, grid="major")
ax2.set_title("(b)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

fig.tight_layout()
place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=5.0, columnspacing=0.7, handlelength=1.3)
place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=5.0, columnspacing=0.7, handlelength=1.3)
export_figure(fig, OUT_DIR, "fig6", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "learned.csv"], preset="springer_snjnl", dpi=600)

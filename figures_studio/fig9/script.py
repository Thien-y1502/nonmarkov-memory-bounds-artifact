import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

ob = pd.read_csv(DATA_DIR / "obstruction.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.05))
m_vals = sorted(ob.M.unique())
m_cols = {m: col for m, col in zip(m_vals, [OI["blue"], OI["green"], OI["gold"], OI["vermilion"]])}
m_marks = {m: mk for m, mk in zip(m_vals, ["o", "s", "^", "D"])}
for m in m_vals:
    sub = ob[ob.M == m]
    ax1.scatter(sub.floor, sub.measured, color=m_cols[m], marker=m_marks[m], s=32, alpha=0.86, edgecolors="white", linewidths=0.45, label=f"$M={m}$")
    ax2.scatter(sub.Omega_w, sub.measured / sub.floor, color=m_cols[m], marker=m_marks[m], s=32, alpha=0.86, edgecolors="white", linewidths=0.45, label=f"$M={m}$")
lim_lo, lim_hi = -0.002, max(ob.floor.max(), ob.measured.max()) * 1.12
ax1.plot([0.0, 0.11], [0.0, 0.11], ls="--", color=OI["grey"], lw=1.2, label="Analytic floor")
ax1.set(xlim=(lim_lo, 0.108), ylim=(lim_lo, lim_hi), xlabel="Analytic integral lower bound", ylabel="Measured correlation mismatch")
style_axes(ax1, grid="major")
ax1.set_title("(a)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

ax2.axhline(1.0, ls="--", color=OI["grey"], lw=1.2)
ax2.set(xlabel=r"Weighted mode budget $\Omega_w$", ylabel="Measured / analytic bound")
style_axes(ax2, grid="major")
ax2.set_title("(b)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

fig.tight_layout()
place_top_legend(fig, ncol=5, y=1.01, fontsize=8.6)
export_figure(fig, OUT_DIR, "fig9", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "obstruction.csv"], preset="springer_snjnl", dpi=600)

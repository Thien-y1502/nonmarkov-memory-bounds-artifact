import pathlib, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

per = pd.DataFrame(json.loads((DATA_DIR / "persystem.json").read_text(encoding="utf-8")))
p = per.pivot(index="set", columns="cls", values="td_all")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.30))
a_val, b_val, c_val = p["Free-linear dM2"], p["CP dM2"], p["CP dM1"]
ax1.scatter(a_val, b_val, label=r"$y=\mathrm{CPTP}\,(d_M=2)$ vs $x=\mathrm{Linear}$", color=OI["blue"], s=32, alpha=0.88, marker="o", edgecolors="white", linewidths=0.4)
ax1.scatter(b_val, c_val, label=r"$y=\mathrm{CPTP}\,(d_M=1)$ vs $x=\mathrm{CPTP}\,(d_M=2)$", color=OI["vermilion"], s=34, alpha=0.88, marker="^", edgecolors="white", linewidths=0.4)
lims = [min(a_val.min(), b_val.min(), c_val.min()) * 0.62, max(a_val.max(), b_val.max(), c_val.max()) * 2.2]
ax1.plot(lims, lims, "--", color=OI["grey"], lw=1.2, label="Parity ($y=x$)")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("Reference comparator error")
ax1.set_ylabel("Alternative realization error")
style_axes(ax1, grid="both")
ax1.set_title("(a)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

vals = [a_val.values, b_val.values, c_val.values]
lbs = ["Linear\n$d_M=2$", "CPTP\n$d_M=2$", "CPTP\n$d_M=1$"]
cols = [OI["sky"], OI["green"], OI["vermilion"]]
names = [r"Linear ($d_M=2$)", r"CPTP ($d_M=2$)", r"CPTP ($d_M=1$)"]
for j, dat in enumerate(vals):
    ax2.scatter(np.full(len(dat), j) + np.linspace(-0.11, 0.11, len(dat)), dat, color=cols[j], s=26, alpha=0.82, edgecolors="white", linewidths=0.4)
    ax2.scatter(j, np.median(dat), marker="_", color="black", s=240, lw=2.2, zorder=5)
ax2.set_yscale("log")
ax2.set_ylim(min(a_val.min(), b_val.min(), c_val.min()) * 0.60, max(a_val.max(), b_val.max(), c_val.max()) * 1.65)
ax2.set_xticks(range(3), lbs)
ax2.set_ylabel("Trace-distance error (12 baths)")
style_axes(ax2, grid="both")
ax2.set_title("(b)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

fig.tight_layout()
place_panel_top_legend(ax1, ncol=1, fontsize=8.5, pad=4.5, handlelength=1.3)
h2 = [
    Line2D([], [], linestyle="none", marker="o", ms=5.2, color=OI["sky"], label=r"Linear $d_M=2$"),
    Line2D([], [], linestyle="none", marker="o", ms=5.2, color=OI["green"], label=r"CPTP $d_M=2$"),
    Line2D([], [], linestyle="none", marker="o", ms=5.2, color=OI["vermilion"], label=r"CPTP $d_M=1$"),
    Line2D([], [], linestyle="none", marker="_", ms=10.0, mew=2.0, color="black", label="Median"),
]
place_panel_top_legend(ax2, handles=h2, labels=[x.get_label() for x in h2], ncol=2, fontsize=8.5, pad=4.5, columnspacing=0.7, handlelength=1.2)
export_figure(fig, OUT_DIR, "fig7", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "persystem.json"], preset="springer_snjnl", dpi=600)

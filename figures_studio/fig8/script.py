import pathlib, json, sys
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

pm = pd.DataFrame(json.loads((DATA_DIR / "pseudomode.json").read_text(encoding="utf-8")))
best = pm.loc[pm.groupby("set").pseudomode_td_mean.idxmin()].sort_values("set").reset_index(drop=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.05))
pr, pmv = best.learned_cptpme_dM2_td_mean, best.pseudomode_td_mean
mask_l = pmv > pr
ax1.scatter(pr[mask_l], pmv[mask_l], color=OI["blue"], s=36, marker="o", edgecolors="white", linewidths=0.4, label="Learned lower (9/12)")
ax1.scatter(pr[~mask_l], pmv[~mask_l], color=OI["vermilion"], s=38, marker="s", edgecolors="white", linewidths=0.4, label="Pseudomode lower (3/12)")
low = min(pr.min(), pmv.min()) * 0.65
high = max(pr.max(), pmv.max()) * 2.2
ax1.plot([low, high], [low, high], "--", color=OI["grey"], lw=1.2, label="Parity")
ax1.set(xlim=(low, high), ylim=(low, high), xscale="log", yscale="log",
        xlabel=r"Learned ($W=8,d_M=2$) mean error", ylabel="Best tested pseudomode error")
style_axes(ax1, grid="both")
ax1.set_title("(a)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

rat = np.log10(pmv / pr)
yy = np.arange(len(rat))
ax2.axvline(0, color=OI["grey"], ls="--", lw=1.2)
ax2.scatter(rat[rat > 0], yy[rat > 0], color=OI["blue"], s=34, marker="o", edgecolors="white", linewidths=0.4)
ax2.scatter(rat[rat <= 0], yy[rat <= 0], color=OI["vermilion"], s=36, marker="s", edgecolors="white", linewidths=0.4)
ax2.set_yticks(yy, [f"{i + 1}" for i in yy])
ax2.set_xlabel(r"$\log_{10}(e_{\mathrm{PM}} / e_{\mathrm{learned}})$")
ax2.set_ylabel("Held-out parameter-set index")
style_axes(ax2, grid="major")
ax2.set_title("(b)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

fig.tight_layout()
place_top_legend(fig, ncol=3, y=1.01, fontsize=8.6)
export_figure(fig, OUT_DIR, "fig8", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "pseudomode.json"], preset="springer_snjnl", dpi=600)

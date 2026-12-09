import pathlib, re, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

def param_parse(name: str) -> dict:
    d = dict(re.findall(r"(epsilon|Delta|lambda|gamma|beta)-([0-9.]+?)(?=_|$)", name))
    return {k: float(v) for k, v in d.items()}

hk = pd.read_csv(DATA_DIR / "hankel.csv")
hk50 = hk[hk.n == 50]
sv = np.load(DATA_DIR / "hankel_sv.npz")
sets = hk50[["set", "gam", "lam", "beta"]].drop_duplicates()
sels = [
    ("Slow", sets.sort_values(["gam", "beta"], ascending=[True, False]).iloc[0]["set"], OI["blue"], "-o"),
    ("Fast", sets.sort_values(["gam", "beta"], ascending=[False, True]).iloc[0]["set"], OI["vermilion"], "-s"),
]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 3.10), gridspec_kw={"width_ratios": [1.12, 0.95, 1.22]})
for lab, sname, col, mk in sels:
    vals = sv[f"{sname}|50"]
    gval = param_parse(sname)["gamma"]
    ax1.plot(range(1, 41), vals[:40], mk, ms=2.6, lw=1.45, color=col, label=f"{lab} ($\\gamma={gval:g}$)")
for dl, sty, col in [(0.003, "--", OI["green"]), (0.01, ":", OI["purple"])]:
    ax1.axhline(50 * dl, color=col, lw=1.35, ls=sty, label=f"$\\delta={dl:g}$")
ax1.set_yscale("log")
ax1.set_ylim(1e-10, 1e4)
ax1.set_xlabel("Singular-value index $j$")
ax1.set_ylabel("Singular value of $H_{50}$")
style_axes(ax1, grid="both")
ax1.set_title("(a)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

ct = hk50.groupby("delta").dstar.value_counts().unstack(fill_value=0).sort_index(ascending=False)
x = np.arange(len(ct))
ax2.plot(x, ct.get(2, pd.Series(index=ct.index, data=0)).values, "o-", color=OI["blue"], lw=1.7, ms=5.0, label=r"$d_{\mathrm{LB}}=2$")
ax2.plot(x, ct.get(1, pd.Series(index=ct.index, data=0)).values, "s--", color=OI["vermilion"], lw=1.5, ms=4.6, label=r"$d_{\mathrm{LB}}=1$")
ax2.set_xticks(x, [f"{v:g}" for v in ct.index])
ax2.set_xlabel(r"Tolerance $\delta$")
ax2.set_ylabel("Parameter sets (of 144)")
ax2.set_ylim(-8, 156)
ax2.set_xlim(-0.22, len(ct) - 0.78)
style_axes(ax2, grid="major")
ax2.set_title("(b)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

mat = hk50[(hk50.delta == 0.003) & (hk50.src == "D2")].groupby(["gam", "beta"]).dstar.mean().unstack().sort_index()
cmap = plt.get_cmap("cividis").copy()
cmap.set_bad(color="#E2E8F0", alpha=1.0)
im = ax3.imshow(np.ma.masked_invalid(mat.values), cmap=cmap, vmin=1.0, vmax=2.0, origin="lower", aspect="auto")
for r_i in range(mat.shape[0]):
    for c_i in range(mat.shape[1]):
        if np.isnan(mat.values[r_i, c_i]):
            ax3.add_patch(Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0, facecolor="#E2E8F0", hatch="///", edgecolor="#94A3B8", linewidth=0.5, zorder=3))
ax3.set_xlabel(r"Inverse temperature $\beta$")
ax3.set_ylabel(r"Bath cutoff $\gamma$")
ax3.set_xticks(range(len(mat.columns)), [f"{v:g}" for v in mat.columns])
ax3.set_yticks(range(len(mat.index)), [f"{v:g}" for v in mat.index])
cb = fig.colorbar(im, ax=ax3, fraction=0.052, pad=0.04)
cb.set_label(r"Mean $d_{\mathrm{LB}}$")
ax3.set_title("(c)", loc="left", pad=4, fontweight="bold", fontsize=10.0)

fig.tight_layout()
place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=5.0, columnspacing=0.7, handlelength=1.3)
place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=5.0, columnspacing=0.7, handlelength=1.3)
nan_patch = Patch(facecolor="#E2E8F0", hatch="///", edgecolor="#94A3B8", linewidth=0.6, label="Unpaired grid (NaN)")
place_panel_top_legend(ax3, handles=[nan_patch], labels=["Unpaired grid (NaN)"], ncol=1, fontsize=8.5, pad=5.0, handlelength=1.3)

export_figure(fig, OUT_DIR, "fig4", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "hankel.csv"], preset="springer_snjnl", dpi=600)

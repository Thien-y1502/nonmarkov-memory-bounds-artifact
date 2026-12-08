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

def param_parse(name: str) -> dict:
    d = dict(re.findall(r"(epsilon|Delta|lambda|gamma|beta)-([0-9.]+?)(?=_|$)", name))
    return {k: float(v) for k, v in d.items()}

hk = pd.read_csv(DATA_DIR / "hankel.csv")
hk50 = hk[hk.n == 50]
sv = np.load(DATA_DIR / "hankel_sv.npz")
sets = hk50[["set", "gam", "lam", "beta"]].drop_duplicates()
sels = [
    ("Slow, cold", sets.sort_values(["gam", "beta"], ascending=[True, False]).iloc[0]["set"], OI["blue"], "-o"),
    ("Fast, hot", sets.sort_values(["gam", "beta"], ascending=[False, True]).iloc[0]["set"], OI["vermilion"], "-s"),
]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.7), gridspec_kw={"width_ratios": [1.15, 0.95, 1.25]})
for lab, sname, col, mk in sels:
    vals = sv[f"{sname}|50"]
    gval = param_parse(sname)["gamma"]
    ax1.plot(range(1, 41), vals[:40], mk, ms=3.0, lw=1.6, color=col, label=f"{lab} ($\\gamma={gval:g}$)")
for dl, sty, col in [(0.003, "--", OI["green"]), (0.01, ":", OI["purple"])]:
    ax1.axhline(50 * dl, color=col, lw=1.4, ls=sty, label=f"$n\\delta$ ($\\delta={dl:g}$)")
ax1.set_yscale("log")
ax1.set_ylim(1e-10, 1e4)
ax1.set_xlabel("Singular-value index $j$")
ax1.set_ylabel("Singular value of $H_{50}$")
ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
style_axes(ax1, grid="both")
ax1.text(0.02, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

ct = hk50.groupby("delta").dstar.value_counts().unstack(fill_value=0).sort_index(ascending=False)
x = np.arange(len(ct))
ax2.plot(x, ct.get(2, pd.Series(index=ct.index, data=0)).values, "o-", color=OI["blue"], lw=1.8, ms=5.5, label=r"$d_{\mathrm{LB}}=2$")
ax2.plot(x, ct.get(1, pd.Series(index=ct.index, data=0)).values, "s--", color=OI["vermilion"], lw=1.6, ms=5.0, label=r"$d_{\mathrm{LB}}=1$")
ax2.set_xticks(x, [f"{v:g}" for v in ct.index])
ax2.set_xlabel(r"Tolerance $\delta$")
ax2.set_ylabel("Parameter sets (of 144)")
ax2.set_ylim(0, 158)
ax2.legend(frameon=False, loc="center right", fontsize=9.0)
style_axes(ax2, grid="major")
ax2.text(0.02, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

mat = hk50[(hk50.delta == 0.003) & (hk50.src == "D2")].groupby(["gam", "beta"]).dstar.mean().unstack().sort_index()
im = ax3.imshow(mat.values, cmap="cividis", vmin=1.0, vmax=2.0, origin="lower", aspect="auto")
ax3.set_xlabel(r"Inverse temperature $\beta$")
ax3.set_ylabel(r"Bath cutoff $\gamma$")
ax3.set_xticks(range(len(mat.columns)), [f"{v:g}" for v in mat.columns])
ax3.set_yticks(range(len(mat.index)), [f"{v:g}" for v in mat.index])
cb = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.03)
cb.set_label(r"Mean $d_{\mathrm{LB}}$")
ax3.text(0.02, 1.05, "(c)", transform=ax3.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
export_figure(fig, OUT_DIR, "fig4", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "hankel.csv"], preset="springer_snjnl", dpi=600)

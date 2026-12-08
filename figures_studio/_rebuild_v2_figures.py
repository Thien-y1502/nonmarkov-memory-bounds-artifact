#!/usr/bin/env python3
"""Rebuild all V2 figures (fig1..fig3 TikZ lmodern --| + fig4..fig9 Matplotlib cmr10) for 21_J24_NonMarkov_Memory_Bounds."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw

STUDIO_V2 = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(STUDIO_V2))
from compile_tikz import compile_tikz

PAPER_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
DATA_DIR = PAPER_DIR / "experiments" / "results"
FIG_STUDIO = PAPER_DIR / "figures_studio"
OVERLEAF = PAPER_DIR / "overleaf_package"


def build_tikz_diagrams() -> None:
    fig1_tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{oiBlue}{HTML}{0072B2}
\definecolor{oiOrange}{HTML}{E69F00}
\definecolor{oiGreen}{HTML}{009E73}
\definecolor{oiVerm}{HTML}{D55E00}
\definecolor{oiSlate}{HTML}{334155}
\begin{document}
\begin{tikzpicture}[
  >=Latex,
  font=\normalsize,
  box/.style={draw=#1, fill=#1!9, rounded corners=2pt, line width=0.95pt, minimum height=13mm, align=center, inner sep=6pt},
  hdr/.style={font=\normalsize\bfseries, text=oiSlate},
  arr/.style={-{Latex[length=2.4mm]}, line width=0.95pt, color=oiSlate},
  biarr/.style={{Latex[length=2.3mm]}-{Latex[length=2.3mm]}, line width=0.95pt, color=oiSlate}
]
\node[hdr] (h1) at (3.7, 1.55) {Microscopic Open-System Trajectory};
\node[box=oiBlue, minimum width=30mm] (sys1) at (0, 0) {Qubit $S$\\$\mathbb{C}^2$};
\node[box=oiOrange, minimum width=46mm] (bath) at (7.4, 0) {Bosonic Bath $B$\\Spectral kernel $C(t),\, J(\omega)$};
\draw[biarr, color=oiVerm] (sys1.east) -- node[above=3pt, font=\small, text=black] {$\sigma_z \otimes B$} (bath.west);

\node[hdr] (h2) at (3.7, -2.75) {Time-Homogeneous CPTP Memory Embedding};
\node[box=oiBlue, minimum width=30mm] (sys2) at (0, -4.35) {Qubit $S$\\$\mathbb{C}^2$};
\node[box=oiGreen, minimum width=46mm] (mem) at (7.4, -4.35) {Auxiliary Register $M$\\$\mathbb{C}^{d_M}$ (Liouville dim $4d_M^2$)};
\draw[biarr, color=oiBlue] (sys2.east) -- node[above=3pt, font=\small, align=center, text=black] {Joint CPTP\\$\mathcal{E}$ on $S\!\otimes\!M$} (mem.west);

\draw[arr, dashed] (3.7, -0.78) -- node[right=5pt, font=\small, align=left, text=black] {Reduced maps $\Phi_{t_k}$\\on $t_k = k\Delta t$} (3.7, -2.30);

\node[draw=oiGreen!70!black, fill=oiGreen!5, rounded corners=2pt, line width=0.75pt, inner sep=5pt, font=\small, text=black] (eqnote) at (3.7, -5.85)
{$\widehat{\rho}_k = \operatorname{Tr}_M\!\bigl[\mathcal{E}^k(\rho_0 \otimes \tau_M)\bigr], \quad d_M \ge \lceil\sqrt{r_\delta}/2\rceil$};
\draw[arr] (3.7, -5.10) -- (eqnote.north);
\end{tikzpicture}
\end{document}
"""

    fig2_tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{oiBlue}{HTML}{0072B2}
\definecolor{oiGreen}{HTML}{009E73}
\definecolor{oiOrange}{HTML}{E69F00}
\definecolor{oiPurple}{HTML}{CC79A7}
\definecolor{oiSlate}{HTML}{334155}
\begin{document}
\begin{tikzpicture}[
  >=Latex,
  font=\normalsize,
  bx/.style={draw=#1, fill=#1!9, rounded corners=2pt, line width=0.95pt, minimum height=13mm, minimum width=36mm, align=center, inner sep=6pt},
  arr/.style={-{Latex[length=2.4mm]}, line width=0.95pt, color=oiSlate}
]
\node[bx=oiBlue] (a) at (0, 0) {Superoperator Sequence\\$S_0, S_1, \ldots, S_{2n-2} \in \mathbb{C}^{4\times 4}$};
\node[bx=oiGreen] (b) at (6.5, 0) {Block Hankel Matrix\\$H_n = [S_{i+j}] \in \mathbb{C}^{4n\times 4n}$};
\node[bx=oiOrange] (c) at (14.2, 0) {Singular Spectrum\\$\sigma_j(H_n) > n\delta$ cutoff};

\node[bx=oiBlue] (d) at (6.5, -2.65) {Time-Homogeneous Factor\\$\widehat{S}_k = P E^k J,\; \widehat{H}_n = \mathcal{O}_n\mathcal{C}_n$};
\node[bx=oiPurple] (e) at (14.2, -2.65) {Lower Witness Bound\\$r_\delta(H_n) \le 4d_M^2 \;\Rightarrow\; d_{\mathrm{LB}} = \lceil\sqrt{r_\delta}/2\rceil$};

\draw[arr] (a.east) -- (b.west);
\draw[arr] (b.east) -- (c.west);
\draw[arr, dashed] (b.south) -- node[left=4pt, font=\small] {$\|\widehat{S}_k - S_k\|_F \le \delta$} (d.north);
\draw[arr] (c.south) -- node[right=4pt, font=\small] {Weyl shift} (e.north);
\draw[arr] (d.east) -- node[above=3pt, font=\small, align=center] {Rank\\bound} (e.west);
\end{tikzpicture}
\end{document}
"""

    fig3_tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{oiBlue}{HTML}{0072B2}
\definecolor{oiGreen}{HTML}{009E73}
\definecolor{oiOrange}{HTML}{E69F00}
\definecolor{oiSlate}{HTML}{334155}
\begin{document}
\begin{tikzpicture}[
  >=Latex,
  font=\normalsize,
  bb/.style={draw=#1, fill=#1!9, rounded corners=2pt, line width=0.95pt, minimum height=11mm, minimum width=32mm, align=center, inner sep=5pt},
  arr/.style={-{Latex[length=2.4mm]}, line width=0.95pt, color=oiSlate},
  biarr/.style={{Latex[length=2.2mm]}-{Latex[length=2.2mm]}, line width=0.95pt, color=oiBlue}
]
\node[font=\normalsize\bfseries, text=oiSlate] at (5.4, 2.55) {Positive-Weight Damped Pseudomodes \& Independent Reservoirs};

\node[bb=oiBlue, minimum height=14mm] (s) at (0, 0) {Qubit $S$\\$\frac{\varepsilon}{2}\sigma_z + \frac{\Delta}{2}\sigma_x$};
\coordinate (bus) at (2.25, 0);

\node[bb=oiGreen] (a) at (4.9, 1.55) {Mode $a_1$ ($\Omega_1, w_1$)};
\node[bb=oiGreen] (b) at (4.9, 0.00) {Mode $a_2$ ($\Omega_2, w_2$)};
\node[font=\normalsize] at (4.9, -0.90) {$\vdots$};
\node[bb=oiGreen] (c) at (4.9, -1.80) {Mode $a_M$ ($\Omega_M, w_M$)};

\node[bb=oiOrange] (ra) at (9.6, 1.55) {Reservoir $\Gamma_1\mathcal{D}[a_1]$};
\node[bb=oiOrange] (rb) at (9.6, 0.00) {Reservoir $\Gamma_2\mathcal{D}[a_2]$};
\node[bb=oiOrange] (rc) at (9.6, -1.80) {Reservoir $\Gamma_M\mathcal{D}[a_M]$};

\draw[line width=0.95pt, color=oiBlue] (s.east) -- (bus);
\draw[biarr] (bus) |- (a.west);
\draw[biarr] (bus) -- (b.west);
\draw[biarr] (bus) |- (c.west);

\draw[arr, dashed] (a.east) -- (ra.west);
\draw[arr, dashed] (b.east) -- (rb.west);
\draw[arr, dashed] (c.east) -- (rc.west);

\node[draw=oiSlate!55, fill=oiBlue!5, rounded corners=2pt, line width=0.7pt, inner sep=4pt, font=\small, align=center] at (0, -1.80)
{Fock cutoff $n_{\mathrm{cut}}$\\Hilbert dim $d_M = n_{\mathrm{cut}}^M$};
\end{tikzpicture}
\end{document}
"""

    for name, code in [("fig1", fig1_tex), ("fig2", fig2_tex), ("fig3", fig3_tex)]:
        d = FIG_STUDIO / name
        d.mkdir(parents=True, exist_ok=True)
        tex_path = d / f"{name}.tex"
        tex_path.write_text(code, encoding="utf-8")
        res = compile_tikz(tex_path, d, stem=name, overleaf_pdf=OVERLEAF / f"{name}.pdf", dpi=600)
        print(f"[TikZ] {name}: {res}")


COMMON_HEADER = '''import pathlib, re, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\_SHARED_Q1_STUDIO_V2")
from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes

DATA_DIR = pathlib.Path(r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\21_J24_NonMarkov_Memory_Bounds\\experiments\\results")
OUT_DIR = pathlib.Path(__file__).resolve().parent
OVERLEAF_PDF = pathlib.Path(r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\21_J24_NonMarkov_Memory_Bounds\\overleaf_package") / (OUT_DIR.name + ".pdf")
apply_style(preset="springer_snjnl")
'''


FIG_SCRIPTS = {
    "fig4": COMMON_HEADER + r'''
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
''',
    "fig5": COMMON_HEADER + r'''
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
ax1.legend(frameon=False, loc="upper right", fontsize=9.0)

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
export_figure(fig, OUT_DIR, "fig5", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "era.csv"], preset="springer_snjnl", dpi=600)
''',
    "fig6": COMMON_HEADER + r'''
lr = pd.read_csv(DATA_DIR / "learned.csv")
x_lr = lr[lr.part == "offgrid"].groupby(["set", "dM"]).td_all.mean().reset_index()
piv = x_lr.pivot(index="set", columns="dM", values="td_all")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
for _, row in piv.iterrows():
    ax1.plot(row.index, row.values, color=OI["grey"], lw=0.75, alpha=0.35)
med = piv.median()
ax1.plot(med.index, med.values, "o-", lw=2.0, ms=6.0, color=OI["blue"], label="Across-set median")
ax1.set_ylabel("Mean trace distance")
ax1.set_xlabel(r"Memory register dimension $d_M$")
ax1.set_xticks([1, 2, 3, 4])
ax1.legend(frameon=False, loc="upper right", fontsize=9.0)
style_axes(ax1, grid="major")
ax1.text(0.02, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

ref = piv[2]
ratio = piv.div(ref, axis=0)
for dm, col in [(1, OI["vermilion"]), (3, OI["green"]), (4, OI["blue"])]:
    dat = ratio[dm]
    jit = np.linspace(-0.10, 0.10, len(dat))
    ax2.scatter(np.full(len(dat), dm) + jit, dat, alpha=0.42, s=18, color=col, edgecolors="none")
    ax2.scatter(dm, dat.mean(), color="black", marker="_", s=260, lw=2.2, zorder=5,
                label="Group mean" if dm == 1 else None)
ax2.axhline(1.0, color=OI["grey"], ls="--", lw=1.2, label="Parity ($1.0$)")
ax2.set_ylabel(r"Error ratio relative to $d_M=2$")
ax2.set_xticks([1, 3, 4])
ax2.set_xlabel(r"Memory register dimension $d_M$")
ax2.legend(frameon=False, loc="upper right", fontsize=9.0)
style_axes(ax2, grid="major")
ax2.text(0.02, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
export_figure(fig, OUT_DIR, "fig6", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "learned.csv"], preset="springer_snjnl", dpi=600)
''',
    "fig7": COMMON_HEADER + r'''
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
''',
    "fig8": COMMON_HEADER + r'''
pm = pd.DataFrame(json.loads((DATA_DIR / "pseudomode.json").read_text(encoding="utf-8")))
best = pm.loc[pm.groupby("set").pseudomode_td_mean.idxmin()].sort_values("set").reset_index(drop=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
pr, pmv = best.learned_cptpme_dM2_td_mean, best.pseudomode_td_mean
mask_l = pmv > pr
ax1.scatter(pr[mask_l], pmv[mask_l], color=OI["blue"], s=42, marker="o", label="Learned lower (9/12)")
ax1.scatter(pr[~mask_l], pmv[~mask_l], color=OI["vermilion"], s=45, marker="s", label="Pseudomode lower (3/12)")
low = min(pr.min(), pmv.min()) * 0.65
high = max(pr.max(), pmv.max()) * 2.2
ax1.plot([low, high], [low, high], "--", color=OI["grey"], lw=1.2)
ax1.set(xlim=(low, high), ylim=(low, high), xscale="log", yscale="log",
        xlabel=r"Learned ($W=8,d_M=2$) mean error", ylabel="Best tested pseudomode error")
ax1.legend(frameon=False, loc="upper left", fontsize=8.8)
style_axes(ax1, grid="both")
ax1.text(0.02, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

rat = np.log10(pmv / pr)
yy = np.arange(len(rat))
ax2.axvline(0, color=OI["grey"], ls="--", lw=1.2)
ax2.scatter(rat[rat > 0], yy[rat > 0], color=OI["blue"], s=38, marker="o")
ax2.scatter(rat[rat <= 0], yy[rat <= 0], color=OI["vermilion"], s=40, marker="s")
ax2.set_yticks(yy, [f"{i + 1:02d}" for i in yy])
ax2.set_xlabel(r"$\log_{10}(e_{\mathrm{PM}} / e_{\mathrm{learned}})$")
ax2.set_ylabel("Held-out parameter-set index")
style_axes(ax2, grid="major")
ax2.text(0.02, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
export_figure(fig, OUT_DIR, "fig8", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "pseudomode.json"], preset="springer_snjnl", dpi=600)
''',
    "fig9": COMMON_HEADER + r'''
ob = pd.read_csv(DATA_DIR / "obstruction.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65))
m_vals = sorted(ob.M.unique())
m_cols = {m: col for m, col in zip(m_vals, [OI["blue"], OI["green"], OI["gold"], OI["vermilion"]])}
m_marks = {m: mk for m, mk in zip(m_vals, ["o", "s", "^", "D"])}
for m in m_vals:
    sub = ob[ob.M == m]
    ax1.scatter(sub.floor, sub.measured, color=m_cols[m], marker=m_marks[m], s=36, alpha=0.88, label=f"$M={m}$")
    ax2.scatter(sub.Omega_w, sub.measured / sub.floor, color=m_cols[m], marker=m_marks[m], s=36, alpha=0.88, label=f"$M={m}$")
lim = [min(ob.floor.min(), ob.measured.min()) * 0.75, max(ob.floor.max(), ob.measured.max()) * 1.25]
ax1.plot(lim, lim, ls="--", color=OI["grey"], lw=1.2, label="Analytic floor")
ax1.set(xlim=lim, ylim=lim, xlabel="Analytic integral lower bound", ylabel="Measured correlation mismatch")
ax1.legend(frameon=False, loc="upper left", fontsize=8.8, ncol=2)
style_axes(ax1, grid="major")
ax1.text(0.02, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

ax2.axhline(1.0, ls="--", color=OI["grey"], lw=1.2)
ax2.set(xlabel=r"Weighted mode budget $\Omega_w$", ylabel="Measured / analytic bound")
style_axes(ax2, grid="major")
ax2.text(0.02, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

fig.tight_layout()
export_figure(fig, OUT_DIR, "fig9", overleaf_pdf=OVERLEAF_PDF, source_csvs=[DATA_DIR / "obstruction.csv"], preset="springer_snjnl", dpi=600)
''',
}


def build_contact_sheet() -> None:
    pngs = [FIG_STUDIO / f"fig{i}" / f"fig{i}.png" for i in range(1, 10)]
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    tw, th = 720, 460
    cols = 3
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        scale = min((tw - 30) / im.width, (th - 45) / im.height)
        nw, nh = int(im.width * scale), int(im.height * scale)
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        x0 = c * tw + (tw - nw) // 2
        y0 = r * th + 28 + (th - 35 - nh) // 2
        canvas.paste(resized, (x0, y0))
        draw.text((c * tw + 12, r * th + 8), f"fig{idx + 1}", fill=(20, 20, 20))
    canvas.save(FIG_STUDIO / "visual_v2_contact_sheet.png", quality=90)


def main() -> None:
    build_tikz_diagrams()
    for name, code in FIG_SCRIPTS.items():
        d = FIG_STUDIO / name
        d.mkdir(parents=True, exist_ok=True)
        sp = d / "script.py"
        sp.write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, str(sp)], check=True)
        print(f"[Matplotlib] {name} built via {sp.name}")
    build_contact_sheet()
    print("21_J24 V2 figure suite complete (9 figures).")


if __name__ == "__main__":
    main()

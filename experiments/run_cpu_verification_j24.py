"""CPU Supplementary Verification for 21_J24_NonMarkov_Memory_Bounds.

Runs strictly on CPU (NumPy/SciPy) to close L4-L10 empirical gaps:
1. Fine tolerance sweep (8 tolerances from 3e-2 to 3e-4) across all 144 baths at n=30 and n=50
   using the archived exact singular spectra in hankel_sv.npz.
2. Independent 120-case synthetic Haar-random Stinespring CPTP control (40 each for d_M in {1,2,3})
   verifying Theorem 1 (0/120 violations) and quantifying witness tightness d_LB / d_M.
3. Paired configuration-level statistical inference (10,000 bootstrap CIs + Wilcoxon signed-rank
   p-values) on learned.csv comparing d_M=2 against d_M in {1,3,4} on held-out grid and off-grid sets.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PAPER_DIR = Path(__file__).resolve().parents[1]
RES_DIR = PAPER_DIR / "experiments" / "results"


def audit_hankel_sweep() -> None:
    npz = np.load(RES_DIR / "hankel_sv.npz", allow_pickle=True)
    sets = sorted({k.rsplit("|", 1)[0] for k in npz.keys()})
    assert len(sets) == 144, f"Expected 144 sets, got {len(sets)}"
    deltas = [0.03, 0.01, 0.005, 0.003, 0.002, 0.001, 0.0005, 0.0003]

    rows = []
    for d in deltas:
        cnt30 = {1: 0, 2: 0, 3: 0}
        cnt50 = {1: 0, 2: 0, 3: 0}
        agree = 0
        for s in sets:
            sv30 = npz[f"{s}|30"]
            sv50 = npz[f"{s}|50"]
            r30 = int(np.sum(sv30 > 30 * d))
            r50 = int(np.sum(sv50 > 50 * d))
            d30 = max(1, math.ceil(math.sqrt(r30) / 2.0))
            d50 = max(1, math.ceil(math.sqrt(r50) / 2.0))
            cnt30[min(d30, 3)] = cnt30.get(min(d30, 3), 0) + 1
            cnt50[min(d50, 3)] = cnt50.get(min(d50, 3), 0) + 1
            if d30 == d50:
                agree += 1
        rows.append({
            "delta": d,
            "n50_d1": cnt50[1],
            "n50_d2": cnt50[2],
            "n50_d3plus": cnt50[3],
            "n30_d1": cnt30[1],
            "n30_d2": cnt30[2],
            "n30_d3plus": cnt30[3],
            "agree_n30_n50_pct": round(100.0 * agree / len(sets), 2),
        })

    out_p = RES_DIR / "hankel_tolerance_sweep.csv"
    with out_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Hankel fine sweep saved:", rows)


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 0, np.abs(d), 1.0)
    return q * ph[np.newaxis, :]


def random_cptp_superop(d_joint: int, kraus_rank: int, rng: np.random.Generator) -> np.ndarray:
    # Build random CPTP channel via Haar isometry V: C^d -> C^(d*kraus_rank)
    u = haar_unitary(d_joint * kraus_rank, rng)[:, :d_joint]
    kraus = [u[a * d_joint : (a + 1) * d_joint, :] for a in range(kraus_rank)]
    # Vectorized superoperator E in row-major basis: vec(K X K^dag) = (K \otimes K^*) vec(X)
    e = np.zeros((d_joint * d_joint, d_joint * d_joint), dtype=np.complex128)
    for k in kraus:
        e += np.kron(k, k.conj())
    return e


def run_synthetic_cptp_control_120() -> None:
    rng = np.random.default_rng(202612)
    n_win = 30
    k_max = 2 * n_win - 1  # 59 maps S_0..S_58
    deltas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    rows = []
    violations = 0

    for d_m in (1, 2, 3):
        d_joint = 2 * d_m
        for trial in range(40):
            # Random pure/mixed memory state tau_M
            psi = rng.normal(size=(d_m, d_m)) + 1j * rng.normal(size=(d_m, d_m))
            tau = psi @ psi.conj().T
            tau /= np.trace(tau)
            # Joint CPTP map (Kraus rank <= d_joint)
            e_mat = random_cptp_superop(d_joint, kraus_rank=max(2, d_m), rng=rng)

            # Build exact injection J (vec(X) -> vec(X \otimes tau)) and partial trace P
            # Row-major index of (a,b) in C^2 \otimes C^d_M
            j_mat = np.zeros((d_joint * d_joint, 4), dtype=np.complex128)
            for r0 in range(2):
                for c0 in range(2):
                    basis = np.zeros((2, 2), dtype=np.complex128)
                    basis[r0, c0] = 1.0
                    j_mat[:, 2 * r0 + c0] = np.kron(basis, tau).reshape(-1)

            p_mat = np.zeros((4, d_joint * d_joint), dtype=np.complex128)
            for idx in range(d_joint * d_joint):
                mat = np.zeros(d_joint * d_joint, dtype=np.complex128)
                mat[idx] = 1.0
                mat4 = mat.reshape(2, d_m, 2, d_m)
                tr_s = np.einsum("aibi->ab", mat4)
                p_mat[:, idx] = tr_s.reshape(-1)

            delta_pert = deltas[(trial) % len(deltas)]
            s_seq = []
            cur = j_mat.copy()
            for _ in range(k_max):
                s_exact = p_mat @ cur
                noise = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
                noise *= (0.5 * delta_pert) / max(np.linalg.norm(noise, "fro"), 1e-12)
                s_seq.append(s_exact + noise)
                cur = e_mat @ cur

            # Build H_n
            h_n = np.zeros((4 * n_win, 4 * n_win), dtype=np.complex128)
            for i in range(n_win):
                for j in range(n_win):
                    h_n[4 * i : 4 * (i + 1), 4 * j : 4 * (j + 1)] = s_seq[i + j]
            sv = np.linalg.svd(h_n, compute_uv=False)
            r_delta = int(np.sum(sv > n_win * delta_pert))
            d_lb = max(1, math.ceil(math.sqrt(r_delta) / 2.0))
            ok = d_lb <= d_m
            if not ok:
                violations += 1
            rows.append({
                "true_dM": d_m,
                "trial": trial,
                "delta": delta_pert,
                "r_delta": r_delta,
                "d_LB": d_lb,
                "valid_bound": ok,
                "tight_match": (d_lb == d_m),
            })

    out_p = RES_DIR / "synthetic_cptp_control_120.csv"
    with out_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tight = {dm: sum(r["tight_match"] for r in rows if r["true_dM"] == dm) for dm in (1, 2, 3)}
    print(f"Synthetic 120 CPTP control: violations={violations}/120, tight_counts={tight}")


def run_learned_paired_stats() -> None:
    with (RES_DIR / "learned.csv").open("r", encoding="utf-8") as f:
        lr = list(csv.DictReader(f))
    # Average over seeds per (part, set, dM)
    by_key = {}
    for r in lr:
        k = (r["part"], r["set"], int(r["dM"]))
        by_key.setdefault(k, []).append(float(r["td_all"]))
    means = {k: float(np.mean(v)) for k, v in by_key.items()}

    rng = np.random.default_rng(202612)
    stats_rows = []
    for part in sorted({k[0] for k in means}):
        sets = sorted({k[1] for k in means if k[0] == part})
        ref = np.array([means[(part, s, 2)] for s in sets])
        for dm in (1, 3, 4):
            cand = np.array([means[(part, s, dm)] for s in sets])
            diff = cand - ref  # positive => dM=2 has lower error
            boot = np.array([
                np.mean(diff[rng.integers(0, len(diff), size=len(diff))])
                for _ in range(10000)
            ])
            ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
            w_stat, p_val = wilcoxon(cand, ref, zero_method="wilcox")
            stats_rows.append({
                "partition": part,
                "n_baths": len(sets),
                "comparison": f"dM={dm} minus dM=2",
                "mean_cand": round(float(np.mean(cand)), 6),
                "mean_dM2": round(float(np.mean(ref)), 6),
                "mean_diff": round(float(np.mean(diff)), 6),
                "ci95_low": round(float(ci_lo), 6),
                "ci95_high": round(float(ci_hi), 6),
                "wilcoxon_p": float(f"{p_val:.3e}"),
            })

    out_p = RES_DIR / "learned_paired_stats.csv"
    with out_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        w.writeheader()
        w.writerows(stats_rows)
    print("Learned paired stats:")
    for sr in stats_rows:
        print(" ", sr)


def main() -> None:
    audit_hankel_sweep()
    run_synthetic_cptp_control_120()
    run_learned_paired_stats()


if __name__ == "__main__":
    main()

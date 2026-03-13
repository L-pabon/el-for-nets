"""Focused ablation: variant × ridge × alpha, with rich diagnostics.

Defaults locked: center=False, adjoint_solver="ridge", polish=True.
Ablates: variant (GN vs score), ridge (1e-8, 1e-10, 1e-12), alpha (0.05, 0.40).

Usage:  python ablation_focused.py [M] [n_jobs]
"""
import sys
import math
import itertools
import numpy as np
import torch
import multiprocessing as mp
from tqdm import tqdm

from simulation import generate_data, axis_point
from optimizers import fit_teacher, fit_student
from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output, negloglik_batch, ifel_ci,
)

torch.set_default_dtype(torch.double)

# ── Ablation grid ─────────────────────────────────────────────────────

VARIANTS = ["gauss_newton", "score"]
RIDGES = [1e-8, 1e-10, 1e-12]
ALPHAS = [0.05, 0.40]

CONFIGS = list(itertools.product(VARIANTS, RIDGES, ALPHAS))

_V = {"gauss_newton": "GN", "score": "SC"}

CONFIG_NAMES = [
    f"{_V[v]}_r{-int(math.log10(r))}_a{int(100*(1-a))}"
    for v, r, a in CONFIGS
]


# ── Worker ─────────────────────────────────────────────────────────────

def _trial_worker(task):
    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    d_in, h1, h2, sigma = 1, 2, 2, 0.40
    theta_true = torch.as_tensor(task["theta_true"])
    test_x1 = task["test_x1"]
    test_pts = [axis_point(v, d_in=d_in) for v in test_x1]
    n_pts = len(test_pts)
    n_configs = len(CONFIGS)

    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)

    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M)

    psi_trues = [float(net_output(theta_true, x, d_in, h1, h2))
                 for x in test_pts]

    covered = np.zeros((n_configs, n_pts), dtype=int)
    finite_ci = np.zeros((n_configs, n_pts), dtype=int)

    # Accumulate per-config diagnostics (averaged over query points)
    diag_accum = {
        "frac_ael": np.zeros(n_configs),
        "g_bar_norm": np.zeros(n_configs),
        "phi_bar_abs": np.zeros(n_configs),
        "cond_A": np.zeros(n_configs),
        "center_ess": np.zeros(n_configs),
        "center_max_weight": np.zeros(n_configs),
        "center_eta_abs": np.zeros(n_configs),
        "hull_margin": np.zeros(n_configs),
        "modes_kept": np.zeros(n_configs),
    }

    for ci, (variant, ridge, alpha) in enumerate(CONFIGS):
        for j, x_star in enumerate(test_pts):
            try:
                res = ifel_ci(
                    theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                    alpha=alpha, variant=variant, ridge=ridge,
                    adjoint_solver="ridge",
                    el_mode="el_then_ael", center=False)
                lo, hi = res["ci"]
                if np.isfinite(lo) and np.isfinite(hi):
                    finite_ci[ci, j] = 1
                    if lo <= psi_trues[j] <= hi:
                        covered[ci, j] = 1

                # Accumulate diagnostics
                diag_accum["frac_ael"][ci] += res.get("frac_ael", 0)
                diag_accum["g_bar_norm"][ci] += res.get("g_bar_norm", 0)
                diag_accum["phi_bar_abs"][ci] += abs(res.get("phi_bar", 0))
                diag_accum["cond_A"][ci] += res.get("cond_A", 0)
                ess = res.get("center_ess", np.nan)
                diag_accum["center_ess"][ci] += (ess if np.isfinite(ess) else 0)
                mw = res.get("center_max_weight", np.nan)
                diag_accum["center_max_weight"][ci] += (mw if np.isfinite(mw) else 0)
                eta = res.get("center_eta", np.nan)
                diag_accum["center_eta_abs"][ci] += (abs(eta) if np.isfinite(eta) else 0)
                hm = res.get("center_hull_margin", np.nan)
                diag_accum["hull_margin"][ci] += (hm if np.isfinite(hm) else 0)
                si = res.get("solve_info", {})
                diag_accum["modes_kept"][ci] += si.get("modes_kept", n_params(d_in, h1, h2))
            except Exception:
                pass

    # Average diagnostics over query points
    for k in diag_accum:
        diag_accum[k] /= n_pts

    return {"covered": covered, "finite_ci": finite_ci, "diag": diag_accum}


# ── Main ───────────────────────────────────────────────────────────────

def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else min(16, mp.cpu_count())

    test_x1 = [-2.0, 0.0, 2.0]
    n_grid = [120, 500]

    d_in, h1, h2 = 1, 2, 2
    theta_true = fit_teacher(d_in, h1, h2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()

    for n_val in n_grid:
        print(f"\n{'='*90}")
        print(f"  n = {n_val},  M = {M},  workers = {n_jobs}")
        print(f"  Fixed: center=False, solver=ridge, polish=True")
        print(f"  Ablating: variant x ridge x alpha = "
              f"{len(VARIANTS)}x{len(RIDGES)}x{len(ALPHAS)} = {len(CONFIGS)}")
        print(f"{'='*90}")

        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list, "test_x1": test_x1}
                 for m in range(M)]

        n_configs = len(CONFIGS)
        n_pts = len(test_x1)
        covered_total = np.zeros((n_configs, n_pts), dtype=int)
        finite_total = np.zeros((n_configs, n_pts), dtype=int)
        diag_total = {
            "frac_ael": np.zeros(n_configs),
            "g_bar_norm": np.zeros(n_configs),
            "phi_bar_abs": np.zeros(n_configs),
            "cond_A": np.zeros(n_configs),
            "center_ess": np.zeros(n_configs),
            "center_max_weight": np.zeros(n_configs),
            "center_eta_abs": np.zeros(n_configs),
            "hull_margin": np.zeros(n_configs),
            "modes_kept": np.zeros(n_configs),
        }

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_trial_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                covered_total += out["covered"]
                finite_total += out["finite_ci"]
                for k in diag_total:
                    diag_total[k] += out["diag"][k]

        # Average diagnostics
        for k in diag_total:
            diag_total[k] /= M

        # ── Coverage table ────────────────────────────────────────────
        # Group by alpha
        for alpha in ALPHAS:
            nominal = 1.0 - alpha
            print(f"\n  --- alpha={alpha}, nominal={nominal:.0%} ---\n")

            hdr = f"  {'config':>14s} |"
            for v in test_x1:
                hdr += f"  x={v:+.1f}"
            hdr += " |   avg  | fin%"
            hdr += " | %ael  |g_bar| |phi_b| cond_A    ESS  w_max  |eta|  hull_m"
            print(hdr)
            print(f"  {'-' * (len(hdr) - 2)}")

            # Filter configs for this alpha
            idxs = [i for i, (_, _, a) in enumerate(CONFIGS) if a == alpha]
            # Sort by avg coverage
            rows = []
            for ci in idxs:
                covs = [covered_total[ci, j] / M for j in range(n_pts)]
                rows.append((ci, np.mean(covs)))
            rows.sort(key=lambda x: -x[1])

            for ci, avg_cov in rows:
                v_name, ridge_val, _ = CONFIGS[ci]
                label = f"{_V[v_name]}_r{-int(math.log10(ridge_val))}"
                row = f"  {label:>14s} |"
                for j in range(n_pts):
                    c = covered_total[ci, j] / M
                    row += f"  {c:.3f}"
                fin_pct = 100.0 * finite_total[ci].sum() / (M * n_pts)
                d = diag_total
                row += f" | {avg_cov:.3f}  | {fin_pct:3.0f}%"
                row += f" | {d['frac_ael'][ci]:4.2f}"
                row += f"  {d['g_bar_norm'][ci]:.1e}"
                row += f"  {d['phi_bar_abs'][ci]:.1e}"
                row += f"  {d['cond_A'][ci]:.1e}"
                row += f"  {d['center_ess'][ci]:5.1f}"
                row += f"  {d['center_max_weight'][ci]:.3f}"
                row += f"  {d['center_eta_abs'][ci]:.2f}"
                row += f"  {d['hull_margin'][ci]:.3f}"
                print(row)


if __name__ == "__main__":
    main()

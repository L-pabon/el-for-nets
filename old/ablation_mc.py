"""MC coverage ablation: variant × center × solver × polish × n.

16 configs at each sample size, M trials each, parallelized with spawn.

Usage:  python ablation_mc.py [M] [n_jobs]
"""
import sys
import math
import itertools
import numpy as np
import torch
import multiprocessing as mp
from tqdm import tqdm

from simulation import generate_data, axis_point
from optimizers import fit_teacher, _newton_polish
from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output, negloglik_batch, ifel_ci,
)

torch.set_default_dtype(torch.double)

# ── Ablation grid ─────────────────────────────────────────────────────

VARIANTS = ["gauss_newton", "score"]
CENTERS = [True, False]
SOLVERS = ["ridge", "truncated_pinv"]
POLISHES = [True, False]

CONFIGS = list(itertools.product(VARIANTS, CENTERS, SOLVERS, POLISHES))

_SHORT = {
    "gauss_newton": "GN", "score": "SC",
    True: "C", False: "U",
    "ridge": "ridg", "truncated_pinv": "trnc",
}

CONFIG_NAMES = [
    f"{_SHORT[v]}_{_SHORT[c]}_{_SHORT[s]}_{'pol' if p else 'adam'}"
    for v, c, s, p in CONFIGS
]


# ── Adam-only fit (no polish) ─────────────────────────────────────────

def _adam_only_fit(X, y, sigma, d_in, h1, h2, seed):
    """Replicate the Adam phase of fit_student without Newton polish."""
    p = n_params(d_in, h1, h2)
    gen = torch.Generator().manual_seed(seed)
    theta = (0.2 * torch.randn(p, generator=gen)).requires_grad_(True)
    optimizer = torch.optim.Adam([theta], lr=0.02)
    loss_fn = lambda th: negloglik_batch(th, X, y, sigma, d_in, h1, h2)
    for _ in range(5000):
        optimizer.zero_grad()
        loss = loss_fn(theta)
        loss.backward()
        optimizer.step()
    return theta.detach().clone()


# ── Worker ─────────────────────────────────────────────────────────────

def _trial_worker(task):
    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    d_in, h1, h2, sigma, alpha = 1, 2, 2, 0.40, 0.05
    theta_true = torch.as_tensor(task["theta_true"])
    test_x1 = task["test_x1"]
    test_pts = [axis_point(v, d_in=d_in) for v in test_x1]
    n_pts = len(test_pts)
    n_configs = len(CONFIGS)

    # Generate data
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)

    # Fit: Adam only (seed+M matches fit_student's internal seed+0 when called with seed+M)
    fit_seed = seed + M
    theta_adam = _adam_only_fit(X, y, sigma, d_in, h1, h2, seed=fit_seed)

    # Fit: Adam + Newton polish (same Adam init, then polish)
    loss_fn = lambda th: negloglik_batch(th, X, y, sigma, d_in, h1, h2)
    theta_polished, _ = _newton_polish(theta_adam, loss_fn, grad_tol=1e-10)

    # Precompute true values at test points
    psi_trues = [float(net_output(theta_true, x, d_in, h1, h2))
                 for x in test_pts]

    # Evaluate all configs
    covered = np.zeros((n_configs, n_pts), dtype=int)
    finite_ci = np.zeros((n_configs, n_pts), dtype=int)

    for ci, (variant, center, solver, polish) in enumerate(CONFIGS):
        theta = theta_polished if polish else theta_adam
        for j, x_star in enumerate(test_pts):
            try:
                res = ifel_ci(
                    theta, X, y, x_star, sigma, d_in, h1, h2,
                    alpha=alpha, variant=variant, ridge=1e-10,
                    adjoint_solver=solver, el_mode="el_then_ael",
                    center=center)
                lo, hi = res["ci"]
                if np.isfinite(lo) and np.isfinite(hi):
                    finite_ci[ci, j] = 1
                    if lo <= psi_trues[j] <= hi:
                        covered[ci, j] = 1
            except Exception:
                pass

    return {"covered": covered, "finite_ci": finite_ci}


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
        print(f"\n{'='*72}")
        print(f"  n = {n_val},  M = {M},  workers = {n_jobs}")
        print(f"  configs = {len(CONFIGS)} "
              f"(variant×center×solver×polish = 2×2×2×2)")
        print(f"{'='*72}")

        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list, "test_x1": test_x1}
                 for m in range(M)]

        n_configs = len(CONFIGS)
        n_pts = len(test_x1)
        covered_total = np.zeros((n_configs, n_pts), dtype=int)
        finite_total = np.zeros((n_configs, n_pts), dtype=int)

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_trial_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                covered_total += out["covered"]
                finite_total += out["finite_ci"]

        # ── Print results table ───────────────────────────────────────
        nominal = 0.95
        print(f"\n  Nominal coverage: {nominal:.2f}\n")

        # Header
        hdr = f"  {'config':>18s} |"
        for v in test_x1:
            hdr += f"  x={v:+.1f}"
        hdr += " |   avg  | finite%"
        print(hdr)
        print(f"  {'-' * (len(hdr) - 2)}")

        # Sort by average coverage (descending) for readability
        avgs = []
        for ci in range(n_configs):
            covs = [covered_total[ci, j] / M for j in range(n_pts)]
            avgs.append((ci, np.mean(covs)))
        avgs.sort(key=lambda x: -x[1])

        for ci, avg_cov in avgs:
            row = f"  {CONFIG_NAMES[ci]:>18s} |"
            for j in range(n_pts):
                c = covered_total[ci, j] / M
                row += f"  {c:.3f}"
            fin_pct = 100.0 * finite_total[ci].sum() / (M * n_pts)
            row += f" | {avg_cov:.3f}  | {fin_pct:5.1f}%"
            print(row)

        # Summary: best config
        best_ci, best_avg = avgs[0]
        v, c, s, p = CONFIGS[best_ci]
        print(f"\n  Best: {CONFIG_NAMES[best_ci]} "
              f"(avg coverage = {best_avg:.3f})")
        print(f"    variant={v}, center={c}, solver={s}, polish={p}")


if __name__ == "__main__":
    main()

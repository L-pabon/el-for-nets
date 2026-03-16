"""Truth-stat coverage calibration: nominal vs actual coverage across alpha.

For each MC trial, computes the EL statistic at psi_true for each method,
then checks stat <= chi2_1(1-alpha) across a dense alpha grid.
Methods: IFEL-score-ctr, IFEL-GN-ctr, TR1/TR2 variants (all centered).

Usage:  python truth_stat_coverage.py [M] [n_jobs]
"""
import sys
import numpy as np
import torch
import multiprocessing as mp
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

from simulation import generate_data, axis_point
from optimizers import fit_teacher, fit_student
from ifel_core import (
    compute_ifel_pseudovalues, el_ratio_mean_1d, ifel_tr_stat_at_psi,
    net_output,
)

torch.set_default_dtype(torch.double)

# ── Methods: (label, variant, n_relin) ────────────────────────────────
METHODS = [
    ("IFEL-score-ctr", "score",        0),
    ("IFEL-GN-ctr",    "gauss_newton",  0),
    ("IFEL-TR1-score", "score",        1),
    ("IFEL-TR1-GN",    "gauss_newton",  1),
    ("IFEL-TR2-score", "score",        2),
    ("IFEL-TR2-GN",    "gauss_newton",  2),
]
METHOD_NAMES = [m[0] for m in METHODS]

# Alpha grid
ALPHAS = np.concatenate([
    np.arange(0.01, 0.10, 0.01),
    np.arange(0.10, 0.50, 0.05),
    np.arange(0.50, 0.91, 0.10),
])
CHI2_CUTOFFS = chi2.ppf(1.0 - ALPHAS, df=1)

TEST_X1 = [-2.0, -0.5, 1.5, 2.5]


# ── Worker ────────────────────────────────────────────────────────────

def _worker(task):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    d_in, h1, h2, sigma = 1, 2, 2, 0.40
    ridge = 1e-10
    theta_true = torch.as_tensor(task["theta_true"])
    test_pts = [axis_point(v, d_in=d_in) for v in TEST_X1]
    n_pts = len(test_pts)
    n_alphas = len(ALPHAS)
    n_methods = len(METHODS)

    # Generate data & fit
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M)

    # covered[method_idx, alpha_idx, pt_idx]
    covered = np.zeros((n_methods, n_alphas, n_pts), dtype=np.int8)

    for j, x_star in enumerate(test_pts):
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))

        for m_idx, (_, variant, n_relin) in enumerate(METHODS):
            try:
                if n_relin == 0:
                    ifel = compute_ifel_pseudovalues(
                        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                        variant=variant, ridge=ridge,
                        adjoint_solver="ridge", center=True)
                    v = ifel["v"].detach().cpu().numpy()
                    res = el_ratio_mean_1d(v, psi_true, mode="el")
                    if not res["success"]:
                        continue
                    stat = float(res["stat"])
                else:
                    tr_out = ifel_tr_stat_at_psi(
                        theta_hat, X, y, x_star, psi_true, sigma,
                        d_in, h1, h2,
                        variant=variant, ridge=ridge, n_relin=n_relin,
                        outer_mode="el", inner_mode="el",
                        adjoint_solver="ridge",
                        max_refit_iter=200, refit_grad_tol=1e-12)
                    if not tr_out["success"]:
                        continue
                    stat = float(tr_out["stat"])

                covered[m_idx, :, j] = (stat <= CHI2_CUTOFFS).astype(np.int8)
            except Exception:
                pass

    return covered


# ── Main ──────────────────────────────────────────────────────────────

def run(M=400, n_jobs=8, n_vals=(200, 500)):
    d_in, h1, h2 = 1, 2, 2
    theta_true = fit_teacher(d_in, h1, h2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    nominal = 1.0 - ALPHAS
    n_methods = len(METHODS)
    n_alphas = len(ALPHAS)
    n_pts = len(TEST_X1)
    n_rows = len(n_vals)

    coverage_by_n = {}

    for n_val in n_vals:
        print(f"\n--- n={n_val}, M={M}, workers={n_jobs} ---")
        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list}
                 for m in range(M)]

        covered_total = np.zeros((n_methods, n_alphas, n_pts), dtype=int)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                covered_total += out

        coverage_by_n[n_val] = covered_total / M

    # ── Plot ──────────────────────────────────────────────────────────
    method_colors = {
        "IFEL-score-ctr": "#d62728",
        "IFEL-GN-ctr":    "#1f77b4",
        "IFEL-TR1-score": "#ff7f0e",
        "IFEL-TR1-GN":    "#2ca02c",
        "IFEL-TR2-score": "#9467bd",
        "IFEL-TR2-GN":    "#8c564b",
    }
    method_styles = {
        "IFEL-score-ctr": "-",
        "IFEL-GN-ctr":    "-",
        "IFEL-TR1-score": "--",
        "IFEL-TR1-GN":    "--",
        "IFEL-TR2-score": ":",
        "IFEL-TR2-GN":    ":",
    }

    n_cols = n_pts + 1
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.0 * n_cols, 4.0 * n_rows),
                             squeeze=False)

    for row, n_val in enumerate(n_vals):
        coverage = coverage_by_n[n_val]
        titles = [f"x = {v:+.1f}" for v in TEST_X1] + ["average"]

        for col in range(n_cols):
            ax = axes[row][col]

            se_curve = np.sqrt(nominal * (1 - nominal) / M)
            ax.fill_between(nominal, nominal - 2*se_curve,
                            nominal + 2*se_curve,
                            color="gray", alpha=0.15, label="2 MC-SE")
            ax.plot([0.5, 1.0], [0.5, 1.0], "k-", lw=1, alpha=0.4)

            for mi, name in enumerate(METHOD_NAMES):
                if col < n_pts:
                    cov = coverage[mi, :, col]
                else:
                    cov = coverage[mi, :, :].mean(axis=1)

                ax.plot(nominal, cov,
                        color=method_colors[name],
                        linestyle=method_styles[name],
                        lw=2, label=name, alpha=0.85)

            ax.set_xlim(0.48, 1.01)
            ax.set_ylim(0.48, 1.01)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)

            if row == n_rows - 1:
                ax.set_xlabel("nominal coverage")
            if col == 0:
                ax.set_ylabel(f"n = {n_val}\nactual coverage")
            if row == 0:
                ax.set_title(titles[col])
            if row == 0 and col == 0:
                ax.legend(fontsize=6, loc="upper left")

    fig.suptitle(
        f"Truth-stat coverage calibration  (M={M}, outer=EL strict)",
        fontsize=14, y=1.01)
    fig.tight_layout()
    plt.savefig("truth_stat_coverage.png", dpi=150, bbox_inches="tight")
    print("\nSaved truth_stat_coverage.png")

    # ── Summary table ─────────────────────────────────────────────────
    ai_90 = int(np.argmin(np.abs(ALPHAS - 0.10)))
    ai_95 = int(np.argmin(np.abs(ALPHAS - 0.05)))

    print(f"\n{'Method':<20s}", end="")
    for n_val in n_vals:
        print(f"  n={n_val:>3d}(90%)  n={n_val:>3d}(95%)", end="")
    print()
    print("-" * (20 + 28 * len(n_vals)))

    for mi, name in enumerate(METHOD_NAMES):
        print(f"{name:<20s}", end="")
        for n_val in n_vals:
            cov = coverage_by_n[n_val]
            c90 = cov[mi, ai_90, :].mean()
            c95 = cov[mi, ai_95, :].mean()
            print(f"  {c90:>10.1%}   {c95:>10.1%}", end="")
        print()

    return coverage_by_n


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run(M=M, n_jobs=n_jobs)

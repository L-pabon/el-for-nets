"""Coverage calibration plot: nominal vs actual coverage across alpha levels.

Sweeps alpha from 0.01 to 0.90, M MC trials, parallelized with spawn.
Methods: IFEL-score, IFEL-GN, IFEL-score-centered, Bartlett-corrected
variants, and Wald-linearized.
One row of panels per n; columns = query points + average.

Usage:  python coverage_calibration.py [M] [n_jobs]
"""
import sys
import math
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
from diagnostics import empirical_godambe, output_ci_linearized
from ifel_core import compute_ifel_pseudovalues, el_ratio_mean_1d, net_output

torch.set_default_dtype(torch.double)

# ── Method definitions ───────────────────────────────────────────────

# (label, variant, ridge, center)
IFEL_BASE_METHODS = [
    ("IFEL-score",     "score",        1e-10, False),
    ("IFEL-GN",        "gauss_newton", 1e-10, False),
    ("IFEL-score-ctr", "score",        1e-10, True),
]

IFEL_METHODS = [
    "IFEL-score",
    "IFEL-GN",
    "IFEL-score-ctr",
    "IFEL-score-BC",
    "IFEL-GN-BC",
]

IFEL_BC_MAP = {
    "IFEL-score": "IFEL-score-BC",
    "IFEL-GN": "IFEL-GN-BC",
}

WALD_METHODS = ["Wald"]

ALL_METHODS = IFEL_METHODS + WALD_METHODS

# Alpha grid: dense sweep for smooth curves
ALPHAS = np.concatenate([
    np.arange(0.01, 0.10, 0.01),   # 0.01 .. 0.09
    np.arange(0.10, 0.50, 0.05),   # 0.10 .. 0.45
    np.arange(0.50, 0.91, 0.10),   # 0.50 .. 0.90
])

TEST_X1 = [-2.0, 0.0, 2.0]
CHI2_CUTOFFS = chi2.ppf(1.0 - ALPHAS, df=1)


def _bartlett_factor(v):
    center = float(np.mean(v))
    phi = v - center
    mu2 = float(np.mean(phi**2))
    if mu2 <= 1e-30:
        return np.nan
    mu3 = float(np.mean(phi**3))
    mu4 = float(np.mean(phi**4))
    return 0.5 * mu4 / mu2**2 - (1.0 / 3.0) * mu3**2 / mu2**3


def _el_stat_at_psi(v, psi, el_mode="el_then_ael"):
    if el_mode == "el_then_ael":
        res = el_ratio_mean_1d(v, psi, mode="el")
        if not res["success"]:
            res = el_ratio_mean_1d(v, psi, mode="ael")
        return res
    return el_ratio_mean_1d(v, psi, mode=el_mode)


# ── Worker ───────────────────────────────────────────────────────────

def _trial_worker(task):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    el_mode = "el_then_ael"
    d_in, h1, h2, sigma = 1, 2, 2, 0.40
    theta_true = torch.as_tensor(task["theta_true"])
    test_pts = [axis_point(v, d_in=d_in) for v in TEST_X1]
    n_pts = len(test_pts)
    n_alphas = len(ALPHAS)
    n_ifel = len(IFEL_METHODS)
    n_wald = len(WALD_METHODS)
    n_methods = n_ifel + n_wald
    method_to_idx = {name: i for i, name in enumerate(ALL_METHODS)}

    # Generate data & fit
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M)

    # True values at test points
    psi_trues = [float(net_output(theta_true, x, d_in, h1, h2))
                 for x in test_pts]

    # Godambe geometry for Wald (compute once)
    _, _, geom = empirical_godambe(
        theta_hat, X, y, sigma, d_in, h1, h2,
        ridge=1e-10, bread_mode="gauss_newton",
        return_geometry=True)

    # covered[method_idx, alpha_idx, pt_idx]
    covered = np.zeros((n_methods, n_alphas, n_pts), dtype=np.int8)

    for j, x_star in enumerate(test_pts):
        # IFEL methods
        psi_true = psi_trues[j]
        for name, variant, ridge, center in IFEL_BASE_METHODS:
            try:
                ifel = compute_ifel_pseudovalues(
                    theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                    variant=variant, ridge=ridge,
                    adjoint_solver="ridge",
                    center=center)
                v = ifel["v"].detach().cpu().numpy()
                stat_res = _el_stat_at_psi(v, psi_true, el_mode=el_mode)
                if not stat_res["success"]:
                    continue

                stat = float(stat_res["stat"])
                covered[method_to_idx[name], :, j] = (
                    stat <= CHI2_CUTOFFS
                ).astype(np.int8)

                bc_name = IFEL_BC_MAP.get(name)
                if bc_name is not None:
                    b_bartlett = _bartlett_factor(v)
                    bc_scale = 1.0
                    if np.isfinite(b_bartlett):
                        bc_scale += b_bartlett / v.size
                    covered[method_to_idx[bc_name], :, j] = (
                        stat <= (CHI2_CUTOFFS * bc_scale)
                    ).astype(np.int8)
            except Exception:
                pass

        # Wald method
        for wi, method in enumerate(WALD_METHODS):
            mi = n_ifel + wi
            for ai, alpha in enumerate(ALPHAS):
                try:
                    res = output_ci_linearized(
                        theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                        alpha=alpha, method="linearized")
                    lo, hi = res["ci"]
                    if np.isfinite(lo) and np.isfinite(hi):
                        if lo <= psi_trues[j] <= hi:
                            covered[mi, ai, j] = 1
                except Exception:
                    pass

    return covered


# ── Main ─────────────────────────────────────────────────────────────

def run(M=300, n_jobs=16, n_vals=(120, 250, 500)):
    d_in, h1, h2 = 1, 2, 2
    theta_true = fit_teacher(d_in, h1, h2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    nominal = 1.0 - ALPHAS
    n_methods = len(ALL_METHODS)
    n_alphas = len(ALPHAS)
    n_pts = len(TEST_X1)
    n_rows = len(n_vals)

    # Results: coverage_by_n[n] = (n_methods, n_alphas, n_pts)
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
                    pool.imap_unordered(_trial_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                covered_total += out

        coverage_by_n[n_val] = covered_total / M

    # ── Plot ─────────────────────────────────────────────────────────
    method_colors = {
        "IFEL-score":     "#d62728",
        "IFEL-GN":        "#1f77b4",
        "IFEL-score-ctr": "#ff7f0e",
        "IFEL-score-BC":  "#2ca02c",
        "IFEL-GN-BC":     "#9467bd",
        "Wald":           "#7f7f7f",
    }
    method_styles = {
        "IFEL-score":     "-",
        "IFEL-GN":        "--",
        "IFEL-score-ctr": "-.",
        "IFEL-score-BC":  "-",
        "IFEL-GN-BC":     "--",
        "Wald":           ":",
    }

    n_cols = n_pts + 1  # one per test point + average
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.0 * n_cols, 4.0 * n_rows),
                             squeeze=False)

    for row, n_val in enumerate(n_vals):
        coverage = coverage_by_n[n_val]
        titles = [f"x = {v:+.1f}" for v in TEST_X1] + ["average"]

        for col in range(n_cols):
            ax = axes[row][col]

            # MC standard error band
            for nom in nominal:
                se = math.sqrt(nom * (1 - nom) / M)
                ax.fill_between([nom - 2*se, nom + 2*se],
                                [nom - 2*se, nom + 2*se],
                                alpha=0.0)  # placeholder
            # 2-SE band around diagonal
            se_curve = np.sqrt(nominal * (1 - nominal) / M)
            ax.fill_between(nominal, nominal - 2*se_curve,
                            nominal + 2*se_curve,
                            color="gray", alpha=0.15, label="2 MC-SE")

            # 45-degree ideal line
            ax.plot([0.5, 1.0], [0.5, 1.0], "k-", lw=1, alpha=0.4)

            for mi, name in enumerate(ALL_METHODS):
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
                ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(f"Coverage calibration  (M={M})", fontsize=14, y=1.01)
    fig.tight_layout()
    plt.savefig("coverage_calibration.png", dpi=150, bbox_inches="tight")
    print("\nSaved coverage_calibration.png")

    # ── Print summary table ──────────────────────────────────────────
    print(f"\n{'Method':<20s}", end="")
    for n_val in n_vals:
        print(f"  n={n_val:>3d}(90%)  n={n_val:>3d}(95%)", end="")
    print()
    print("-" * (20 + 28 * len(n_vals)))

    # Find alpha indices closest to 0.10 and 0.05
    ai_90 = int(np.argmin(np.abs(ALPHAS - 0.10)))
    ai_95 = int(np.argmin(np.abs(ALPHAS - 0.05)))

    for mi, name in enumerate(ALL_METHODS):
        print(f"{name:<20s}", end="")
        for n_val in n_vals:
            cov = coverage_by_n[n_val]
            c90 = cov[mi, ai_90, :].mean()
            c95 = cov[mi, ai_95, :].mean()
            print(f"  {c90:>10.1%}   {c95:>10.1%}", end="")
        print()

    return coverage_by_n


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    run(M=M, n_jobs=n_jobs)

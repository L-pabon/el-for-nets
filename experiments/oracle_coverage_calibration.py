"""Oracle-fit coverage calibration: nominal vs empirical coverage.

Sweeps nominal levels for oracle-init IFEL, with and without Bartlett
correction.  Reuses EL stat computation across all nominal levels.

Usage:
    python oracle_coverage_calibration.py [M] [n_jobs]
    Default: M=200, n_jobs=20, n=250
"""
import sys
import math
import multiprocessing as mp
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from tqdm import tqdm

from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output,
    negloglik_batch,
    compute_ifel_pseudovalues, el_ratio_mean_1d,
)
from optimizers import fit_teacher, _newton_polish, _lbfgs_polish
from simulation import generate_data, axis_point

# ── Config ────────────────────────────────────────────────────────────

D_IN, H1, H2 = 1, 2, 2
SIGMA = 0.40
N_VAL = 250
X_VALS = [-2.0, -0.5, 1.5, 2.5]
IFEL_VARIANT = "score"
CENTER = True
NOMINAL_LEVELS = np.concatenate([
    np.arange(0.50, 0.96, 0.05),
    [0.99],
])


# ── Oracle fit ────────────────────────────────────────────────────────

def _fit_oracle(X, y, sigma, d_in, h1, h2, theta_true, seed,
                noise_scale=1e-3):
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(theta_true.shape, generator=gen,
                         dtype=theta_true.dtype, device=theta_true.device)
    theta_init = theta_true.detach().clone() + noise_scale * noise

    def loss_fn(th):
        return negloglik_batch(th, X, y, sigma, d_in, h1, h2)

    theta, info1 = _newton_polish(theta_init, loss_fn, grad_tol=1e-10)
    theta, info2 = _lbfgs_polish(theta, loss_fn, adam_steps=0)
    info1.update(info2)
    return theta, info1


# ── Worker ────────────────────────────────────────────────────────────

def _worker(args):
    """Returns per-x_val: EL stat, b_bartlett, success."""
    torch.set_num_threads(1)
    mc_idx, theta_true, seed_base = args
    seed = seed_base + mc_idx * 1000

    X, y = generate_data(theta_true, seed, D_IN, H1, H2, N_VAL, SIGMA)
    theta_hat, _ = _fit_oracle(X, y, SIGMA, D_IN, H1, H2, theta_true, seed)

    rows = []
    for x_val in X_VALS:
        x_star = axis_point(x_val, D_IN)
        psi_true = float(net_output(theta_true, x_star, D_IN, H1, H2))

        ifel = compute_ifel_pseudovalues(
            theta_hat, X, y, x_star, SIGMA, D_IN, H1, H2,
            variant=IFEL_VARIANT, center=CENTER)
        v = ifel["v"].detach().cpu().numpy()

        # EL stat at psi_true
        el_res = el_ratio_mean_1d(v, psi_true, mode="el")
        stat = float(el_res["stat"]) if el_res["success"] else np.inf
        success = el_res["success"]

        # Bartlett correction factor
        phi = v - float(np.mean(v))
        mu2 = float(np.mean(phi**2))
        mu3 = float(np.mean(phi**3))
        mu4 = float(np.mean(phi**4))
        if mu2 > 1e-30:
            b_bart = 0.5 * mu4 / mu2**2 - (1.0 / 3.0) * mu3**2 / mu2**3
        else:
            b_bart = np.nan

        rows.append({
            "mc": mc_idx,
            "x_val": x_val,
            "stat": stat,
            "success": success,
            "b_bartlett": b_bart,
        })

    return rows


# ── Main ──────────────────────────────────────────────────────────────

def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    print(f"Oracle coverage calibration: M={M}, n_jobs={n_jobs}, n={N_VAL}")

    theta_true = fit_teacher(D_IN, H1, H2, seed=0)
    print(f"Teacher fit: p={n_params(D_IN, H1, H2)}")

    tasks = [(mc, theta_true, 42 + N_VAL) for mc in range(M)]

    if n_jobs <= 1:
        results = [_worker(t) for t in tqdm(tasks)]
    else:
        with mp.Pool(n_jobs) as pool:
            results = list(tqdm(pool.imap(_worker, tasks), total=M))

    all_rows = []
    for batch in results:
        all_rows.extend(batch)

    # ── Compute coverage at each nominal level ────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    titles = ["EL (no correction)", "EL + Bartlett correction"]

    for ax_idx, use_bc in enumerate([False, True]):
        ax = axes[ax_idx]

        # Per x_val curves
        for x_val in X_VALS:
            subset = [r for r in all_rows
                      if r["x_val"] == x_val and r["success"]]
            if not subset:
                continue
            emp_cov = []
            for nom in NOMINAL_LEVELS:
                cutoff = float(chi2.ppf(nom, df=1))
                if use_bc:
                    coverages = []
                    for r in subset:
                        bc = r["b_bartlett"]
                        if np.isfinite(bc):
                            adj_cutoff = cutoff * (1.0 + bc / N_VAL)
                        else:
                            adj_cutoff = cutoff
                        coverages.append(r["stat"] <= adj_cutoff)
                    emp_cov.append(np.mean(coverages))
                else:
                    emp_cov.append(
                        np.mean([r["stat"] <= cutoff for r in subset]))
            ax.plot(NOMINAL_LEVELS, emp_cov, 'o-', markersize=4,
                    label=f"x*={x_val}", alpha=0.7)

        # Overall curve
        success_rows = [r for r in all_rows if r["success"]]
        emp_cov_all = []
        for nom in NOMINAL_LEVELS:
            cutoff = float(chi2.ppf(nom, df=1))
            if use_bc:
                coverages = []
                for r in success_rows:
                    bc = r["b_bartlett"]
                    if np.isfinite(bc):
                        adj_cutoff = cutoff * (1.0 + bc / N_VAL)
                    else:
                        adj_cutoff = cutoff
                    coverages.append(r["stat"] <= adj_cutoff)
                emp_cov_all.append(np.mean(coverages))
            else:
                emp_cov_all.append(
                    np.mean([r["stat"] <= cutoff for r in success_rows]))
        ax.plot(NOMINAL_LEVELS, emp_cov_all, 'ks-', markersize=5,
                linewidth=2, label="overall")

        ax.plot([0.4, 1.0], [0.4, 1.0], 'k--', alpha=0.3, label="ideal")
        ax.set_xlabel("Nominal coverage")
        if ax_idx == 0:
            ax.set_ylabel("Empirical coverage")
        ax.set_title(titles[ax_idx])
        ax.legend(fontsize=8)
        ax.set_xlim(0.48, 1.01)
        ax.set_ylim(0.38, 1.02)
        ax.grid(True, alpha=0.3)

    n_fail = sum(1 for r in all_rows if not r["success"])
    fig.suptitle(f"Oracle-init IFEL coverage calibration\n"
                 f"n={N_VAL}, M={M}, score variant, centered, "
                 f"EL failures={n_fail}/{len(all_rows)}",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig("oracle_coverage_calibration.png", dpi=150)
    print(f"Saved oracle_coverage_calibration.png")

    # Print table
    print(f"\n{'nominal':>8s}", end="")
    for x_val in X_VALS:
        print(f"  x={x_val:>4.1f}", end="")
    print(f"  {'overall':>8s}  {'BC_overall':>10s}")
    print("-" * 70)

    success_rows = [r for r in all_rows if r["success"]]
    for nom in NOMINAL_LEVELS:
        cutoff = float(chi2.ppf(nom, df=1))
        print(f"{nom:>8.2f}", end="")
        for x_val in X_VALS:
            subset = [r for r in success_rows if r["x_val"] == x_val]
            ec = np.mean([r["stat"] <= cutoff for r in subset])
            print(f"  {ec:>7.3f}", end="")
        ec_all = np.mean([r["stat"] <= cutoff for r in success_rows])
        # BC overall
        bc_covs = []
        for r in success_rows:
            bc = r["b_bartlett"]
            adj = cutoff * (1.0 + bc / N_VAL) if np.isfinite(bc) else cutoff
            bc_covs.append(r["stat"] <= adj)
        ec_bc = np.mean(bc_covs)
        print(f"  {ec_all:>8.3f}  {ec_bc:>10.3f}")


if __name__ == "__main__":
    main()

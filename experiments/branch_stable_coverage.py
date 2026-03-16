"""Branch-stable fitting: is root selection the coverage bottleneck?

Tests whether fit_student's random initialization lands in wrong basins,
producing catastrophic psi_hat values that destroy IFEL coverage.

Five fitting strategies:
  1. standard        — fit_student (n_restarts=1)
  2. oracle          — theta_true + 1e-3*noise → Newton → L-BFGS
  3. multi_restart   — fit_student (n_restarts=10)
  4. standard+homotopy_tr — standard fit + homotopy relinearization
  5. oracle+homotopy_tr   — oracle fit + homotopy relinearization

Usage:
    python branch_stable_coverage.py [M] [n_jobs]
    Default: M=400, n_jobs=8, n_vals=(200, 500)
"""
import sys
import math
import multiprocessing as mp
import numpy as np
import torch
from scipy.stats import chi2
from tqdm import tqdm

from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output,
    negloglik_batch, negloglik_weighted,
    compute_ifel_pseudovalues, compute_ifel_pseudovalues_at_base,
    el_ratio_mean_1d,
)
from optimizers import (
    fit_teacher, fit_student, weighted_refit,
    _newton_polish, _lbfgs_polish,
)
from simulation import generate_data, axis_point

# ── Config ────────────────────────────────────────────────────────────

D_IN, H1, H2 = 1, 2, 2
SIGMA = 0.40
ALPHA = 0.30
X_VALS = [-2.0, -0.5, 1.5, 2.5]
IFEL_VARIANT = "score"
CENTER = True
EL_MODE = "el"
HOMOTOPY_K = 20

METHODS = [
    "standard",
    "oracle",
    "multi_restart",
    "standard+homotopy_tr",
    "oracle+homotopy_tr",
]


# ── Oracle fit ────────────────────────────────────────────────────────

def _fit_oracle(X, y, sigma, d_in, h1, h2, theta_true, seed,
                noise_scale=1e-3):
    """Initialize near theta_true, skip Adam, polish with Newton + L-BFGS."""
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


# ── Homotopy TR ───────────────────────────────────────────────────────

def _homotopy_tr(theta_hat, X, y, x_star, psi_true, sigma,
                 d_in, h1, h2, K=HOMOTOPY_K):
    """Homotopy continuation: smoothly tilt weights from uniform to p*.

    Returns (el_stat, success, psi_hat_final, pseudo_dict).
    """
    n = X.shape[0]
    cutoff = float(chi2.ppf(1.0 - ALPHA, df=1))

    # Step 1: compute IFEL pseudo-values at theta_hat with uniform weights
    base_ifel = compute_ifel_pseudovalues(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        variant=IFEL_VARIANT, center=CENTER)
    v = base_ifel["v"].detach().cpu().numpy()

    # Step 2: get EL weights p* at psi_true
    el_res = el_ratio_mean_1d(v, psi_true, mode="el")
    if not el_res["success"]:
        # Can't get EL weights — return failure
        return np.inf, False, base_ifel["psi_hat"], base_ifel

    p_star = torch.as_tensor(
        el_res["weights"][:n], dtype=theta_hat.dtype,
        device=theta_hat.device)
    p_star = p_star / p_star.sum()

    # Step 3: uniform weights
    u = torch.full((n,), 1.0 / n, dtype=theta_hat.dtype,
                   device=theta_hat.device)

    # Step 4: homotopy continuation
    theta_cur = theta_hat.detach().clone()
    for k in range(1, K + 1):
        t = k / K
        w_t = (1.0 - t) * u + t * p_star
        w_t = w_t / w_t.sum()

        theta_cur = weighted_refit(
            theta_cur, X, y, w_t, sigma, d_in, h1, h2,
            adam_steps=0, max_iter=50)

    # Step 5: relinearize at theta_K with final weights
    final_ifel = compute_ifel_pseudovalues_at_base(
        theta_cur, p_star, X, y, x_star, sigma, d_in, h1, h2,
        variant=IFEL_VARIANT, center=CENTER)
    v_final = final_ifel["v"].detach().cpu().numpy()
    el_final = el_ratio_mean_1d(v_final, psi_true, mode="el")

    stat = float(el_final["stat"]) if el_final["success"] else np.inf
    return stat, el_final["success"], final_ifel["psi_hat"], final_ifel


# ── Worker ────────────────────────────────────────────────────────────

def _worker(args):
    """Single MC trial: returns one row per (method, x_val)."""
    torch.set_num_threads(1)  # avoid thread contention in multiprocessing
    mc_idx, n_val, theta_true, seed_base = args
    seed = seed_base + mc_idx * 1000

    # Generate data
    X, y = generate_data(theta_true, seed, D_IN, H1, H2, n_val, SIGMA)

    # ── Fit: standard ──
    theta_std, info_std = fit_student(
        X, y, SIGMA, D_IN, H1, H2, seed=seed, n_restarts=1,
        return_info=True)

    # ── Fit: oracle ──
    theta_orc, info_orc = _fit_oracle(
        X, y, SIGMA, D_IN, H1, H2, theta_true, seed)

    # ── Fit: multi-restart ──
    theta_mr, info_mr = fit_student(
        X, y, SIGMA, D_IN, H1, H2, seed=seed, n_restarts=10,
        return_info=True)

    fits = {
        "standard": (theta_std, info_std),
        "oracle": (theta_orc, info_orc),
        "multi_restart": (theta_mr, info_mr),
    }

    cutoff = float(chi2.ppf(1.0 - ALPHA, df=1))
    rows = []

    for x_val in X_VALS:
        x_star = axis_point(x_val, D_IN)
        psi_true = float(net_output(theta_true, x_star, D_IN, H1, H2))

        for method in METHODS:
            base_method = method.split("+")[0]
            use_homotopy = "+homotopy_tr" in method
            theta_hat, fit_info = fits[base_method]

            psi_hat = float(net_output(theta_hat, x_star, D_IN, H1, H2))
            grad_norm = fit_info.get("grad_norm", np.nan)
            loss = fit_info.get("loss", np.nan)

            # IFEL pseudo-values (score variant, centered)
            ifel = compute_ifel_pseudovalues(
                theta_hat, X, y, x_star, SIGMA, D_IN, H1, H2,
                variant=IFEL_VARIANT, center=CENTER)
            v = ifel["v"].detach().cpu().numpy()
            phi_c = ifel["phi_centered"].detach().cpu().numpy()
            sigma2_IF = float(np.var(phi_c))

            sqrt_n = math.sqrt(n_val)
            sqrt_n_gap = sqrt_n * (psi_hat - psi_true)
            sigma_IF = math.sqrt(sigma2_IF) if sigma2_IF > 0 else np.nan
            Z_n = (sqrt_n * (psi_hat - psi_true) / sigma_IF
                   if sigma_IF > 0 else np.nan)

            if use_homotopy:
                stat, success, _, _ = _homotopy_tr(
                    theta_hat, X, y, x_star, psi_true, SIGMA,
                    D_IN, H1, H2)
            else:
                el_res = el_ratio_mean_1d(v, psi_true, mode=EL_MODE)
                stat = float(el_res["stat"]) if el_res["success"] else np.inf
                success = el_res["success"]

            covered = success and (stat <= cutoff)

            rows.append({
                "mc": mc_idx,
                "n": n_val,
                "method": method,
                "x_val": x_val,
                "psi_true": psi_true,
                "psi_hat": psi_hat,
                "sqrt_n_gap": sqrt_n_gap,
                "sigma2_IF": sigma2_IF,
                "Z_n": Z_n,
                "el_stat": stat,
                "el_success": success,
                "covered": covered,
                "grad_norm": grad_norm,
                "loss": loss,
            })

    return rows


# ── Aggregation & display ─────────────────────────────────────────────

def _aggregate(all_rows, n_val):
    """Print summary tables for one n_val."""
    rows = [r for r in all_rows if r["n"] == n_val]
    if not rows:
        return

    print(f"\n{'='*80}")
    print(f"  n = {n_val}   ({len(rows)} rows, "
          f"M = {len(set(r['mc'] for r in rows))} trials)")
    print(f"{'='*80}")

    # Table: one row per (method, x_val)
    header = (f"{'method':>25s} {'x_val':>6s} {'cov%':>6s} {'R_var':>7s} "
              f"{'E[Z^2]':>7s} {'fail%':>6s} {'mean_loss':>10s} "
              f"{'mean_gnorm':>11s}")
    print(header)
    print("-" * len(header))

    for method in METHODS:
        for x_val in X_VALS:
            subset = [r for r in rows
                      if r["method"] == method and r["x_val"] == x_val]
            if not subset:
                continue

            M = len(subset)
            cov = 100.0 * np.mean([r["covered"] for r in subset])
            fail_pct = 100.0 * np.mean([not r["el_success"] for r in subset])
            mean_loss = np.mean([r["loss"] for r in subset])
            mean_gnorm = np.mean([r["grad_norm"] for r in subset])

            # R_var = Var(v) / sigma2_IF where sigma2_IF is the "expected"
            # IF variance. Since v = psi_hat + phi_centered, Var(v) should
            # equal sigma2_IF/n under correct linearization. R_var > 1
            # means pseudo-values are too wide.
            z2_vals = [r["Z_n"]**2 for r in subset
                       if np.isfinite(r["Z_n"])]
            E_Z2 = np.mean(z2_vals) if z2_vals else np.nan

            s2_vals = [r["sigma2_IF"] for r in subset
                       if np.isfinite(r["sigma2_IF"]) and r["sigma2_IF"] > 0]
            sqn_gaps = [r["sqrt_n_gap"] for r in subset
                        if np.isfinite(r["sqrt_n_gap"])]
            if s2_vals and sqn_gaps:
                var_sqn_gap = np.var(sqn_gaps)
                mean_s2 = np.mean(s2_vals)
                R_var = var_sqn_gap / mean_s2 if mean_s2 > 0 else np.nan
            else:
                R_var = np.nan

            print(f"{method:>25s} {x_val:>6.1f} {cov:>6.1f} {R_var:>7.3f} "
                  f"{E_Z2:>7.3f} {fail_pct:>6.1f} {mean_loss:>10.4f} "
                  f"{mean_gnorm:>11.2e}")

    # Summary: overall coverage per method + Z_n quantiles
    print(f"\n  Overall coverage & Z_n quantiles (n={n_val}):")
    header2 = (f"{'method':>25s} {'cov%':>6s} "
               f"{'Z_2.5%':>8s} {'Z_50%':>8s} {'Z_97.5%':>8s} "
               f"{'E[Z^2]':>8s}")
    print(header2)
    print("-" * len(header2))

    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        if not subset:
            continue
        cov = 100.0 * np.mean([r["covered"] for r in subset])
        z_vals = [r["Z_n"] for r in subset if np.isfinite(r["Z_n"])]
        if z_vals:
            z_arr = np.array(z_vals)
            q025 = np.percentile(z_arr, 2.5)
            q50 = np.percentile(z_arr, 50.0)
            q975 = np.percentile(z_arr, 97.5)
            ez2 = np.mean(z_arr**2)
        else:
            q025 = q50 = q975 = ez2 = np.nan
        print(f"{method:>25s} {cov:>6.1f} "
              f"{q025:>8.3f} {q50:>8.3f} {q975:>8.3f} {ez2:>8.3f}")

    print(f"\n  N(0,1) reference: 2.5%=-1.960, 50%=0.000, "
          f"97.5%=1.960, E[Z^2]=1.000")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_vals = (250,)

    print(f"Branch-stable coverage: M={M}, n_jobs={n_jobs}, "
          f"n_vals={n_vals}")

    # Fit teacher once
    theta_true = fit_teacher(D_IN, H1, H2, seed=0)
    print(f"Teacher fit: p={n_params(D_IN, H1, H2)}, "
          f"||theta_true||={float(theta_true.norm()):.4f}")

    # Print true psi values
    for x_val in X_VALS:
        x_star = axis_point(x_val, D_IN)
        psi = float(net_output(theta_true, x_star, D_IN, H1, H2))
        print(f"  psi_true(x={x_val:.1f}) = {psi:.6f}")

    all_rows = []

    for n_val in n_vals:
        print(f"\n--- Running n={n_val}, M={M} ---")
        seed_base = 42 + n_val

        tasks = [(mc, n_val, theta_true, seed_base) for mc in range(M)]

        if n_jobs <= 1:
            results = [_worker(t) for t in tqdm(tasks, desc=f"n={n_val}")]
        else:
            with mp.Pool(n_jobs) as pool:
                results = list(tqdm(
                    pool.imap(_worker, tasks),
                    total=M, desc=f"n={n_val}"))

        for batch in results:
            all_rows.extend(batch)

        _aggregate(all_rows, n_val)

    print("\nDone.")


if __name__ == "__main__":
    main()

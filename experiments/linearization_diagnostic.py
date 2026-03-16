"""Linearization quality diagnostic.

For each MC trial, computes EL weights at psi_true, then compares:
  - linear prediction:  sum_i q_i * v_i
  - actual refit value: h_x(theta(q))
The gap between these is the IF approximation error that the EL statistic
cannot account for.

Also reports: grad norm of the baseline fit, weighted score norm after refit,
and the EL stat itself, to cross-check whether bad fits or bad linearization
is driving the coverage gap.

Usage:  python linearization_diagnostic.py [M] [n_jobs]
"""
import sys
import numpy as np
import torch
import multiprocessing as mp
from tqdm import tqdm

from simulation import generate_data, axis_point
from optimizers import fit_teacher, fit_student, weighted_refit
from ifel_core import (
    compute_ifel_pseudovalues, el_ratio_mean_1d, net_output,
    negloglik_batch, _score_matrix,
)

torch.set_default_dtype(torch.double)

TEST_X1 = [-2.0, -0.5, 1.5, 2.5]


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

    # Generate data & fit
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M)

    # Baseline fit quality: grad norm of the score equation
    th_check = theta_hat.detach().clone().requires_grad_(True)
    loss_check = negloglik_batch(th_check, X, y, sigma, d_in, h1, h2)
    grad_check = torch.autograd.grad(loss_check, th_check)[0].detach()
    base_grad_norm = float(grad_check.norm())

    # Score balance: ||mean(g_i)||
    scores = _score_matrix(theta_hat, X, y, sigma, d_in, h1, h2)
    score_balance = float(scores.mean(dim=0).norm())

    results = []

    for j, x_star in enumerate(test_pts):
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))

        try:
            # Compute pseudo-values (centered, score variant)
            ifel_score = compute_ifel_pseudovalues(
                theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                variant="score", ridge=ridge,
                adjoint_solver="ridge", center=True)
            v_score = ifel_score["v"].detach().cpu().numpy()

            # Compute pseudo-values (centered, GN variant)
            ifel_gn = compute_ifel_pseudovalues(
                theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                variant="gauss_newton", ridge=ridge,
                adjoint_solver="ridge", center=True)
            v_gn = ifel_gn["v"].detach().cpu().numpy()

            for variant_name, v, ifel_out in [
                ("score", v_score, ifel_score),
                ("GN", v_gn, ifel_gn),
            ]:
                # EL at psi_true
                el_res = el_ratio_mean_1d(v, psi_true, mode="el")
                if not el_res["success"]:
                    continue

                stat = float(el_res["stat"])
                q = el_res["weights"]  # length n
                n = len(q)

                # Linear prediction
                linear_pred = float(np.dot(q, v))

                # Weighted refit
                w_torch = torch.as_tensor(q, dtype=theta_hat.dtype)
                theta_refit, refit_info = weighted_refit(
                    theta_hat, X, y, w_torch, sigma, d_in, h1, h2,
                    max_iter=200, grad_tol=1e-12, return_info=True)

                # Actual prediction under refit
                actual_pred = float(net_output(
                    theta_refit, x_star, d_in, h1, h2))

                # Approximation error
                approx_error = linear_pred - actual_pred

                # Relative error (relative to |psi_true - psi_hat|)
                psi_hat = float(ifel_out["psi_hat"])
                gap = abs(psi_hat - psi_true)
                rel_error = abs(approx_error) / max(gap, 1e-12)

                # Refit quality
                refit_grad_norm = refit_info.get("grad_norm", np.nan)

                results.append({
                    "x_val": TEST_X1[j],
                    "variant": variant_name,
                    "psi_true": psi_true,
                    "psi_hat": psi_hat,
                    "linear_pred": linear_pred,
                    "actual_pred": actual_pred,
                    "approx_error": approx_error,
                    "rel_error": rel_error,
                    "stat": stat,
                    "max_weight": float(np.max(q)),
                    "ess": float(1.0 / np.sum(q**2)),
                    "refit_grad_norm": refit_grad_norm,
                    "base_grad_norm": base_grad_norm,
                    "score_balance": score_balance,
                    "phi_bar": float(ifel_out["phi_bar"]),
                })

        except Exception as e:
            continue

    return results


def run(M=200, n_jobs=8, n_vals=(200, 500)):
    d_in, h1, h2 = 1, 2, 2
    theta_true = fit_teacher(d_in, h1, h2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    for n_val in n_vals:
        print(f"\n{'='*70}")
        print(f"  n={n_val}, M={M}")
        print(f"{'='*70}")

        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list}
                 for m in range(M)]

        all_results = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                all_results.extend(out)

        # Organize by (variant, x_val)
        for variant_name in ["score", "GN"]:
            print(f"\n--- {variant_name} variant ---")
            print(f"{'x':>6s} | {'n_ok':>5s} | {'mean|err|':>10s} | "
                  f"{'med|err|':>10s} | {'p90|err|':>10s} | "
                  f"{'mean rel':>10s} | {'med rel':>10s} | "
                  f"{'mean stat':>10s} | {'med stat':>10s} | "
                  f"{'mean grad':>10s} | {'mean|phi|':>10s}")
            print("-" * 130)

            for x_val in TEST_X1:
                rows = [r for r in all_results
                        if r["variant"] == variant_name
                        and r["x_val"] == x_val]
                if not rows:
                    print(f"{x_val:>+6.1f} | {'---':>5s} |")
                    continue

                errs = np.array([r["approx_error"] for r in rows])
                abs_errs = np.abs(errs)
                rel_errs = np.array([r["rel_error"] for r in rows])
                stats = np.array([r["stat"] for r in rows])
                grads = np.array([r["base_grad_norm"] for r in rows])
                phi_bars = np.array([abs(r["phi_bar"]) for r in rows])

                print(f"{x_val:>+6.1f} | {len(rows):>5d} | "
                      f"{np.mean(abs_errs):>10.4e} | "
                      f"{np.median(abs_errs):>10.4e} | "
                      f"{np.quantile(abs_errs, 0.90):>10.4e} | "
                      f"{np.mean(rel_errs):>10.4f} | "
                      f"{np.median(rel_errs):>10.4f} | "
                      f"{np.mean(stats):>10.4f} | "
                      f"{np.median(stats):>10.4f} | "
                      f"{np.mean(grads):>10.4e} | "
                      f"{np.mean(phi_bars):>10.4e}")

            # Overall summary
            rows_all = [r for r in all_results
                        if r["variant"] == variant_name]
            if rows_all:
                abs_errs = np.abs([r["approx_error"] for r in rows_all])
                stats = np.array([r["stat"] for r in rows_all])
                grads = np.array([r["base_grad_norm"] for r in rows_all])
                print(f"\n  Overall: n_trials={len(rows_all)}, "
                      f"mean|approx_err|={np.mean(abs_errs):.4e}, "
                      f"median|approx_err|={np.median(abs_errs):.4e}")
                print(f"  mean_stat={np.mean(stats):.4f}, "
                      f"median_stat={np.median(stats):.4f}, "
                      f"frac(stat>3.84)={np.mean(stats > 3.84):.3f}")
                print(f"  base_grad_norm: mean={np.mean(grads):.4e}, "
                      f"max={np.max(grads):.4e}, "
                      f"frac(>1e-6)={np.mean(grads > 1e-6):.3f}")


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run(M=M, n_jobs=n_jobs)

"""Variance decomposition: isolate the source of the coverage miss.

For each MC trial and x*, records:
  - psi_hat, psi_true, sqrt_n_gap = sqrt(n) * (psi_hat - psi_true)
  - sigma2_IF = (1/n) sum phi_i^2   (IF variance estimate)
  - Z_n = sqrt(n) * (psi_hat - psi_true) / sigma_IF
  - strict EL success/failure at psi_true
  - stat value (if EL succeeds)

Across MC computes:
  R_var = Var_MC(sqrt_n_gap) / E_MC[sigma2_IF]
  strict EL failure rate
  conditional rejection rate (among EL successes, frac with stat > chi2_95)

Interpretation:
  R_var >> 1 => IF pseudo-values too narrow, undercoverage is fundamental
  R_var ~ 1, high EL failure rate => geometry problem, AEL/ETEL needed
  R_var ~ 1, low failure, high rejection => chi2 cutoff wrong, bootstrap needed

Usage:  python variance_decomp.py [M] [n_jobs]
"""
import sys
import numpy as np
import torch
import multiprocessing as mp
from tqdm import tqdm
from scipy.stats import chi2

from simulation import generate_data, axis_point
from optimizers import fit_teacher, fit_student
from ifel_core import (
    compute_ifel_pseudovalues, el_ratio_mean_1d, net_output,
)

torch.set_default_dtype(torch.double)

TEST_X1 = [-2.0, -0.5, 1.5, 2.5]
D_IN, H1, H2, SIGMA = 1, 2, 2, 0.40
RIDGE = 1e-10
CHI2_95 = float(chi2.ppf(0.95, df=1))


def _worker(task):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    theta_true = torch.as_tensor(task["theta_true"])
    test_pts = [axis_point(v, d_in=D_IN) for v in TEST_X1]

    X, y = generate_data(theta_true, seed=seed, d_in=D_IN, h1=H1, h2=H2,
                         n=n_val, sigma=SIGMA)
    theta_hat, fit_info = fit_student(X, y, SIGMA, D_IN, H1, H2,
                                      seed=seed + M, return_info=True)
    base_grad_norm = fit_info.get("grad_norm", np.nan)

    results = []

    for j, x_star in enumerate(test_pts):
        psi_true = float(net_output(theta_true, x_star, D_IN, H1, H2))
        psi_hat = float(net_output(theta_hat, x_star, D_IN, H1, H2))
        sqrt_n = float(np.sqrt(n_val))
        sqrt_n_gap = sqrt_n * (psi_hat - psi_true)

        for variant in ["score", "gauss_newton"]:
            row = {
                "seed": seed,
                "n": n_val,
                "x_val": TEST_X1[j],
                "variant": variant,
                "base_grad_norm": base_grad_norm,
                "psi_true": psi_true,
                "psi_hat": psi_hat,
                "sqrt_n_gap": sqrt_n_gap,
                "sigma2_IF": np.nan,
                "Z_n": np.nan,
                "el_success": False,
                "el_stat": np.nan,
                "el_reject": False,
                "hull_margin": np.nan,
            }

            try:
                ifel = compute_ifel_pseudovalues(
                    theta_hat, X, y, x_star, SIGMA, D_IN, H1, H2,
                    variant=variant, ridge=RIDGE,
                    adjoint_solver="ridge", center=True)

                # phi_centered = phi - phi_bar (already in the dict)
                phi_c = ifel["phi_centered"].detach().cpu().numpy()
                sigma2_IF = float(np.mean(phi_c ** 2))
                row["sigma2_IF"] = sigma2_IF

                if sigma2_IF > 1e-30:
                    sigma_IF = float(np.sqrt(sigma2_IF))
                    row["Z_n"] = sqrt_n_gap / sigma_IF

                # Strict EL at psi_true
                v = ifel["v"].detach().cpu().numpy()
                res = el_ratio_mean_1d(v, psi_true, mode="el")
                row["el_success"] = bool(res["success"])
                row["hull_margin"] = res.get("hull_margin", np.nan)
                if res["success"]:
                    row["el_stat"] = float(res["stat"])
                    row["el_reject"] = bool(res["stat"] > CHI2_95)

            except Exception:
                pass

            results.append(row)

    return results


def run(M=400, n_jobs=8, n_vals=(200, 500)):
    theta_true = fit_teacher(D_IN, H1, H2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    for n_val in n_vals:
        print(f"\n{'='*80}")
        print(f"  Variance decomposition: n={n_val}, M={M}")
        print(f"{'='*80}")

        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list}
                 for m in range(M)]

        all_results = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_worker, tasks, chunksize=4),
                    total=M, desc=f"n={n_val}"):
                all_results.extend(out)

        # Report
        for variant in ["score", "gauss_newton"]:
            vlabel = "score" if variant == "score" else "GN"
            print(f"\n--- {vlabel} variant ---")
            print(f"{'x':>6s} | {'n_ok':>5s} | {'R_var':>8s} | "
                  f"{'E[Z²]':>8s} | {'Var[Z]':>8s} | {'E[Z]':>8s} | "
                  f"{'EL_fail%':>8s} | {'cond_rej':>8s} | "
                  f"{'cov95':>6s} | {'E[sig2]':>10s} | {'Var(√ng)':>10s}")
            print("-" * 120)

            for x_val in TEST_X1:
                rows = [r for r in all_results
                        if r["variant"] == variant and r["x_val"] == x_val]
                if not rows:
                    continue

                # sqrt(n) * (psi_hat - psi_true)
                sqrt_n_gaps = np.array([r["sqrt_n_gap"] for r in rows])
                var_sqrt_n_gap = float(np.var(sqrt_n_gaps))

                # E[sigma2_IF]
                sig2s = np.array([r["sigma2_IF"] for r in rows
                                  if np.isfinite(r["sigma2_IF"])])
                mean_sig2 = float(np.mean(sig2s)) if len(sig2s) > 0 else np.nan

                # R_var
                R_var = var_sqrt_n_gap / mean_sig2 if (
                    np.isfinite(mean_sig2) and mean_sig2 > 1e-30) else np.nan

                # Z_n statistics
                Zs = np.array([r["Z_n"] for r in rows
                               if np.isfinite(r["Z_n"])])
                if len(Zs) > 0:
                    E_Z = float(np.mean(Zs))
                    Var_Z = float(np.var(Zs))
                    E_Z2 = float(np.mean(Zs ** 2))
                else:
                    E_Z = Var_Z = E_Z2 = np.nan

                # EL failure rate
                n_total = len(rows)
                n_el_ok = sum(1 for r in rows if r["el_success"])
                el_fail_pct = 100.0 * (1.0 - n_el_ok / n_total)

                # Conditional rejection rate (among EL successes)
                el_ok_rows = [r for r in rows if r["el_success"]]
                if el_ok_rows:
                    n_reject = sum(1 for r in el_ok_rows if r["el_reject"])
                    cond_rej = n_reject / len(el_ok_rows)
                else:
                    cond_rej = np.nan

                # Overall coverage: covered = EL succeeds AND stat <= cutoff
                n_covered = sum(1 for r in rows
                                if r["el_success"] and not r["el_reject"])
                cov95 = n_covered / n_total

                print(f"{x_val:>+6.1f} | {n_total:>5d} | "
                      f"{R_var:>8.3f} | {E_Z2:>8.3f} | {Var_Z:>8.3f} | "
                      f"{E_Z:>+8.4f} | {el_fail_pct:>7.1f}% | "
                      f"{cond_rej:>8.3f} | {cov95:>5.1%} | "
                      f"{mean_sig2:>10.4e} | {var_sqrt_n_gap:>10.4e}")

            # Overall summary
            rows_all = [r for r in all_results if r["variant"] == variant]
            sqrt_n_gaps_all = np.array([r["sqrt_n_gap"] for r in rows_all])
            sig2s_all = np.array([r["sigma2_IF"] for r in rows_all
                                  if np.isfinite(r["sigma2_IF"])])
            Zs_all = np.array([r["Z_n"] for r in rows_all
                               if np.isfinite(r["Z_n"])])
            n_el_ok_all = sum(1 for r in rows_all if r["el_success"])
            el_ok_all = [r for r in rows_all if r["el_success"]]
            n_reject_all = sum(1 for r in el_ok_all if r["el_reject"])
            n_covered_all = sum(1 for r in rows_all
                                if r["el_success"] and not r["el_reject"])

            var_all = float(np.var(sqrt_n_gaps_all))
            mean_sig2_all = float(np.mean(sig2s_all)) if len(sig2s_all) > 0 else np.nan
            R_var_all = var_all / mean_sig2_all if (
                np.isfinite(mean_sig2_all) and mean_sig2_all > 1e-30) else np.nan

            print(f"\n  Overall R_var = {R_var_all:.4f}")
            print(f"  Var_MC(sqrt_n_gap) = {var_all:.4e}, "
                  f"E_MC[sigma2_IF] = {mean_sig2_all:.4e}")
            if len(Zs_all) > 0:
                print(f"  E[Z_n] = {np.mean(Zs_all):+.4f}, "
                      f"Var[Z_n] = {np.var(Zs_all):.4f}, "
                      f"E[Z_n^2] = {np.mean(Zs_all**2):.4f}")
            print(f"  Strict EL failure rate = "
                  f"{100*(1 - n_el_ok_all/len(rows_all)):.1f}%")
            print(f"  Conditional rejection rate = "
                  f"{n_reject_all/max(n_el_ok_all,1):.3f} "
                  f"({n_reject_all}/{n_el_ok_all})")
            print(f"  Overall coverage(95%) = "
                  f"{n_covered_all/len(rows_all):.1%} "
                  f"({n_covered_all}/{len(rows_all)})")

            # Z_n distribution diagnostics
            if len(Zs_all) > 10:
                qs = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
                z_qs = np.quantile(Zs_all, qs)
                n01_qs = np.array([float(chi2.ppf(q, df=1)**0.5 *
                                   (1 if q > 0.5 else -1))
                                   for q in qs])
                # Just use standard normal quantiles
                from scipy.stats import norm
                n01_qs = norm.ppf(qs)
                print(f"\n  Z_n quantiles vs N(0,1):")
                print(f"    {'q':>6s} | {'Z_n':>8s} | {'N(0,1)':>8s}")
                for q, zq, nq in zip(qs, z_qs, n01_qs):
                    print(f"    {q:>6.3f} | {zq:>+8.3f} | {nq:>+8.3f}")


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run(M=M, n_jobs=n_jobs)

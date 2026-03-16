"""Data generation, Monte Carlo studies, and CLI entry points."""
import math
import os
import multiprocessing as mp
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass
from matplotlib.widgets import CheckButtons
from scipy.stats import chi2, kstest, cramervonmises
from tqdm import tqdm

from ifel_core import (
    DEFAULT_ACTIVATION, n_params,
    net_output, batch_outputs, negloglik_batch,
    compute_ifel_pseudovalues, el_ratio_mean_1d, ifel_ci_from_values, ifel_ci,
    ifel_tr_stat_at_psi,
)
from optimizers import fit_teacher, fit_student, weighted_refit_local
from diagnostics import (
    empirical_godambe, output_ci_linearized, spectral_diagnostics,
    score_balance_diagnostic, stationarity_diagnostic,
    _accumulate_bread_meat, _assemble_godambe, _as_geometry,
    plot_3d_interactive,
)


# ── Config & data generation ──────────────────────────────────────────

@dataclass(frozen=True)
class DemoConfig:
    d_in: int = 1
    h1: int = 2
    h2: int = 2
    sigma: float = 0.40
    n: int = 120
    alpha: float = 0.05
    input_dist: str = "uniform_box"
    input_box: float = 5.0
    exclude_band: bool = False
    band: tuple = (1.0, 2.0)
    activation: str = DEFAULT_ACTIVATION
    bread_mode: str = "gauss_newton"
    stabilize: str = "sigma_first"
    ridge: float = 1e-15
    ifel_variant: str = "gauss_newton"
    ifel_solver: str = "ridge"
    ifel_trunc_tau: float = 1e-8


def sample_inputs(n, d_in, gen, input_dist="uniform_box", input_box=5.0,
                  exclude_band=False, band=(1.0, 2.0)):
    if input_dist == "uniform_box":
        if not exclude_band:
            return (2.0 * input_box) * torch.rand(n, d_in, generator=gen) - input_box
        x_chunks = []
        need = n
        for _ in range(20):
            m = max(5 * need, n)
            X_all = (2.0 * input_box) * torch.rand(m, d_in, generator=gen) - input_box
            keep = (X_all[:, 0] < band[0]) | (X_all[:, 0] > band[1])
            x_chunks.append(X_all[keep])
            cur = sum(chunk.shape[0] for chunk in x_chunks)
            if cur >= n:
                break
            need = n - cur
        X = torch.cat(x_chunks, dim=0)[:n]
        if X.shape[0] < n:
            raise RuntimeError("Could not sample enough points after band exclusion.")
        return X
    if input_dist == "gaussian":
        return torch.randn(n, d_in, generator=gen)
    raise ValueError(f"Unsupported input_dist: {input_dist}")


def generate_data(theta_true, seed, d_in, h1, h2, n, sigma,
                  activation=DEFAULT_ACTIVATION, input_dist="uniform_box",
                  input_box=5.0, exclude_band=False, band=(1.0, 2.0)):
    gen = torch.Generator().manual_seed(seed)
    X = sample_inputs(n=n, d_in=d_in, gen=gen, input_dist=input_dist,
                      input_box=input_box, exclude_band=exclude_band, band=band)
    y = (batch_outputs(theta_true, X, d_in, h1, h2, activation=activation)
         + sigma * torch.randn(n, generator=gen))
    return X, y


def default_x_star(d_in):
    if d_in == 1: return torch.tensor([0.5])
    if d_in == 2: return torch.tensor([0.75, -0.5])
    return torch.zeros(d_in)


def axis_point(value, d_in, axis=0):
    x = torch.zeros(d_in)
    x[axis] = value
    return x


TRUTH_STAT_METHODS = [
    ("IFEL-score-ctr", "score", 0),
    ("IFEL-GN-ctr", "gauss_newton", 0),
    ("IFEL-TR1-score", "score", 1),
    ("IFEL-TR1-GN", "gauss_newton", 1),
    ("IFEL-TR2-score", "score", 2),
    ("IFEL-TR2-GN", "gauss_newton", 2),
]


# ── Phase 1: local linearization validity ─────────────────────────────

def phase1_local_linearization_validity(
        seed=123, d_in=1, h1=2, h2=2, n=40, sigma=0.40, alpha=0.05,
        variant="gauss_newton", ridge=1e-10, kappa=10.0, n_grid=81,
        adjoint_solver="ridge", trunc_tau=1e-8,
        refit_steps=250, activation=DEFAULT_ACTIVATION):
    theta_true = fit_teacher(d_in, h1, h2, seed=seed, activation=activation,
                             input_dist="uniform_box", input_box=5.0)
    X, y = generate_data(theta_true, seed=seed + 1, d_in=d_in, h1=h1, h2=h2,
                         n=n, sigma=sigma, activation=activation,
                         input_dist="uniform_box", input_box=5.0)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 2,
                            n_restarts=1, activation=activation)
    x_star = default_x_star(d_in)

    base = compute_ifel_pseudovalues(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
        trunc_tau=trunc_tau, activation=activation)
    v0 = base["v"].detach().cpu().numpy()
    center = float(np.mean(v0))
    cutoff = float(chi2.ppf(1.0 - alpha, df=1))

    ifel_ci_out = ifel_ci(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        alpha=alpha, variant=variant, ridge=ridge,
        adjoint_solver=adjoint_solver, trunc_tau=trunc_tau, el_mode="el",
        activation=activation)

    spread = max(float(np.std(v0)), 1e-3)
    psi_grid = np.linspace(center - 3.0 * spread, center + 3.0 * spread, n_grid)

    stat_ifel = np.full(n_grid, np.nan)
    stat_proxy = np.full(n_grid, np.nan)

    for i, psi in enumerate(psi_grid):
        res0 = el_ratio_mean_1d(v0, float(psi), mode="el")
        if not res0["success"]:
            continue
        stat_ifel[i] = res0["stat"]
        w0 = res0["weights"][:n]

        theta_tilt = weighted_refit_local(
            theta_hat, w0, X, y, sigma, d_in, h1, h2,
            A_prox=base["bread"], kappa=kappa, n_steps=refit_steps,
            activation=activation)

        proxy = compute_ifel_pseudovalues(
            theta_tilt, X, y, x_star, sigma, d_in, h1, h2,
            variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
            trunc_tau=trunc_tau, activation=activation)
        v1 = proxy["v"].detach().cpu().numpy()
        res1 = el_ratio_mean_1d(v1, float(psi), mode="el")
        if res1["success"]:
            stat_proxy[i] = res1["stat"]

    def _grid_ci(stats):
        keep = np.isfinite(stats) & (stats <= cutoff)
        if not np.any(keep):
            return (np.nan, np.nan)
        return (float(np.min(psi_grid[keep])), float(np.max(psi_grid[keep])))

    ci_ifel_grid = _grid_ci(stat_ifel)
    ci_proxy_grid = _grid_ci(stat_proxy)

    finite_both = np.isfinite(stat_ifel) & np.isfinite(stat_proxy)
    curve_corr = (float(np.corrcoef(stat_ifel[finite_both],
                                    stat_proxy[finite_both])[0, 1])
                  if np.sum(finite_both) >= 5 else np.nan)

    if np.all(np.isfinite(ci_ifel_grid)) and np.all(np.isfinite(ci_proxy_grid)):
        endpoint_err = max(abs(ci_ifel_grid[0] - ci_proxy_grid[0]),
                           abs(ci_ifel_grid[1] - ci_proxy_grid[1]))
        half_w = 0.5 * (ci_ifel_grid[1] - ci_ifel_grid[0])
        rel_endpoint_err = endpoint_err / max(half_w, 1e-12)
    else:
        endpoint_err = np.nan
        rel_endpoint_err = np.nan

    print()
    print("=== Phase 1: Local Linearization Validity (IFEL) ===")
    print(f"variant                 : {variant}")
    print(f"n, architecture         : n={n}, {d_in}->{h1}->{h2}->1")
    print(f"x_star                  : {x_star.tolist()}")
    print(f"chi2 cutoff (df=1)      : {cutoff:.6f}")
    print(f"IFEL CI (inverted)      : ({ifel_ci_out['ci'][0]:.6f}, "
          f"{ifel_ci_out['ci'][1]:.6f})")
    print(f"IFEL CI (grid)          : ({ci_ifel_grid[0]:.6f}, "
          f"{ci_ifel_grid[1]:.6f})")
    print(f"Proxy CI (grid)         : ({ci_proxy_grid[0]:.6f}, "
          f"{ci_proxy_grid[1]:.6f})")
    print(f"endpoint error (abs)    : {endpoint_err:.6e}")
    print(f"endpoint error / halfw  : {rel_endpoint_err:.6f}")
    print(f"curve correlation       : {curve_corr:.6f}")
    print(f"finite grid points      : IFEL={np.sum(np.isfinite(stat_ifel))}"
          f"/{n_grid}, proxy={np.sum(np.isfinite(stat_proxy))}/{n_grid}")
    print()

    return {
        "psi_grid": psi_grid,
        "stat_ifel": stat_ifel, "stat_proxy": stat_proxy, "cutoff": cutoff,
        "ci_ifel_inverted": ifel_ci_out["ci"],
        "ci_ifel_grid": ci_ifel_grid, "ci_proxy_grid": ci_proxy_grid,
        "endpoint_error_abs": endpoint_err,
        "endpoint_error_rel_halfwidth": rel_endpoint_err,
        "curve_corr": curve_corr, "variant": variant,
    }


# ── Phase 2: Wilks calibration & coverage ─────────────────────────────

def _phase2_trial_worker(task):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    n = int(task["n"])
    trial_idx = int(task["trial_idx"])
    test_x1 = task["test_x1"]
    alphas = task["alphas"]
    base_seed = int(task["base_seed"])
    d_in = int(task["d_in"])
    h1 = int(task["h1"])
    h2 = int(task["h2"])
    sigma = float(task["sigma"])
    ridge = float(task["ridge"])
    variant = task["variant"]
    adjoint_solver = task["adjoint_solver"]
    trunc_tau = float(task["trunc_tau"])
    activation = task["activation"]
    theta_true = torch.as_tensor(task["theta_true"], dtype=torch.double)

    n_pts = len(test_x1)
    n_alpha = len(alphas)
    covered = np.zeros((n_alpha, n_pts), dtype=np.int64)
    finite_ci = np.zeros((n_alpha, n_pts), dtype=np.int64)
    width_sum = np.zeros((n_alpha, n_pts), dtype=np.float64)
    stat_vals = np.full(n_pts, np.nan, dtype=np.float64)

    seed = base_seed + 1_000_000 * int(n) + 10_000 * int(task["M"]) + trial_idx
    X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                         n=n, sigma=sigma, activation=activation,
                         input_dist="uniform_box", input_box=5.0)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 12345,
                            activation=activation)

    for j, x_val in enumerate(test_x1):
        x_star = axis_point(float(x_val), d_in=d_in)
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                    activation=activation))
        ifel = compute_ifel_pseudovalues(
            theta_hat, X, y, x_star, sigma, d_in, h1, h2,
            variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
            trunc_tau=trunc_tau, activation=activation)
        v = ifel["v"].detach().cpu().numpy()

        st = el_ratio_mean_1d(v, psi_true, mode="el")
        if st["success"] and np.isfinite(st["stat"]):
            stat_vals[j] = float(st["stat"])

        for a_idx, alpha in enumerate(alphas):
            ci_res = ifel_ci_from_values(v, alpha=alpha, el_mode="el_then_ael")
            lo, hi = ci_res["ci"]
            if np.isfinite(lo) and np.isfinite(hi):
                finite_ci[a_idx, j] += 1
                width_sum[a_idx, j] += (hi - lo)
                if lo <= psi_true <= hi:
                    covered[a_idx, j] += 1

    return {
        "covered": covered, "finite_ci": finite_ci,
        "width_sum": width_sum, "stat_vals": stat_vals,
    }


def phase2_wilks_calibration_and_coverage(
        n_grid=(80, 120, 200, 400), M_grid=(300, 500),
        test_x1=(-2.0, -0.5, 1.5, 2.5), alphas=(0.10, 0.05),
        base_seed=0, d_in=1, h1=2, h2=2, sigma=0.40,
        ridge=1e-10, n_jobs=16, activation=DEFAULT_ACTIVATION,
        variant="gauss_newton", adjoint_solver="ridge", trunc_tau=1e-8):
    theta_true = fit_teacher(d_in, h1, h2, seed=base_seed, activation=activation,
                             input_dist="uniform_box", input_box=5.0)
    n_jobs_eff = min(int(max(1, n_jobs)), int(os.cpu_count() or 1), 16)
    if n_jobs_eff < 16:
        print(f"Phase 2 requested 16 cores but only {n_jobs_eff} available; "
              f"using {n_jobs_eff}.")
    else:
        print(f"Phase 2 using {n_jobs_eff} worker processes.")

    q_levels = np.array([0.50, 0.90, 0.95, 0.99], dtype=float)

    results = []
    for M in M_grid:
        for n in n_grid:
            n_pts = len(test_x1)
            n_alpha = len(alphas)

            covered = np.zeros((n_alpha, n_pts), dtype=int)
            finite_ci = np.zeros((n_alpha, n_pts), dtype=int)
            width_sum = np.zeros((n_alpha, n_pts), dtype=float)
            stat_true = [[] for _ in range(n_pts)]
            stat_fail = np.zeros(n_pts, dtype=int)

            theta_true_np = theta_true.detach().cpu().numpy()
            tasks = []
            for m in range(M):
                tasks.append({
                    "trial_idx": m, "M": int(M), "n": int(n),
                    "test_x1": tuple(float(v) for v in test_x1),
                    "alphas": tuple(float(a) for a in alphas),
                    "base_seed": int(base_seed),
                    "d_in": int(d_in), "h1": int(h1), "h2": int(h2),
                    "sigma": float(sigma), "ridge": float(ridge),
                    "variant": variant, "adjoint_solver": adjoint_solver,
                    "trunc_tau": float(trunc_tau),
                    "activation": activation, "theta_true": theta_true_np,
                })

            n_workers = min(n_jobs_eff, M)
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                pbar = tqdm(total=M, desc=f"Phase2 n={n}, M={M}")
                for done, out in enumerate(
                        pool.imap_unordered(_phase2_trial_worker, tasks,
                                            chunksize=1), start=1):
                    covered += out["covered"]
                    finite_ci += out["finite_ci"]
                    width_sum += out["width_sum"]
                    for j, sval in enumerate(out["stat_vals"]):
                        if np.isfinite(sval):
                            stat_true[j].append(float(sval))
                        else:
                            stat_fail[j] += 1
                    pbar.update(1)
                    pbar.set_postfix(done=done)
                pbar.close()

            cfg = {
                "n": int(n), "M": int(M),
                "test_x1": list(test_x1), "alphas": list(alphas),
                "coverage": {}, "calibration": {}, "acceptance": {},
            }

            print()
            print(f"=== Phase 2 summary (variant={variant}): n={n}, M={M} ===")
            for a_idx, alpha in enumerate(alphas):
                nominal = 1.0 - alpha
                se_nom = math.sqrt(nominal * (1.0 - nominal) / M)
                print(f"  alpha={alpha:.2f} (nominal={nominal:.2%}, "
                      f"2*MC_SE={2*se_nom:.3f})")
                cfg_cov_alpha = {}
                pass_flags = []
                for j, x_val in enumerate(test_x1):
                    cov = covered[a_idx, j] / M
                    mean_w = width_sum[a_idx, j] / max(finite_ci[a_idx, j], 1)
                    err = abs(cov - nominal)
                    gate = (n >= 120) and (err <= 2.0 * se_nom)
                    pass_flags.append(gate)
                    print(f"    x={x_val:+.1f}: cov={cov:.3f}, |err|={err:.3f}, "
                          f"mean_width={mean_w:.4f}, "
                          f"finite_CI={finite_ci[a_idx, j]}/{M}, gate={gate}")
                    cfg_cov_alpha[str(x_val)] = {
                        "coverage": cov, "mean_width": mean_w,
                        "finite_ci": int(finite_ci[a_idx, j]),
                        "error_abs": err, "gate_pass": bool(gate),
                    }
                cfg["coverage"][str(alpha)] = cfg_cov_alpha
                cfg["acceptance"][f"coverage_alpha_{alpha:.2f}"] = bool(
                    np.mean(pass_flags) >= 0.75)

            ks_by_point = []
            cvm_by_point = []
            q_obs_by_point = {}
            q_theory = chi2.ppf(q_levels, df=1)
            print("  Wilks calibration at psi_true (ordinary EL stat):")
            for j, x_val in enumerate(test_x1):
                vals = np.asarray(stat_true[j], dtype=float)
                if vals.size < 10:
                    ks = np.nan
                    cvm = np.nan
                    q_obs = np.full_like(q_levels, np.nan, dtype=float)
                else:
                    q_obs = np.quantile(vals, q_levels)
                    ks = float(kstest(vals, "chi2", args=(1,)).statistic)
                    cvm = float(cramervonmises(vals, chi2(df=1).cdf).statistic)
                ks_by_point.append(ks)
                cvm_by_point.append(cvm)
                q_obs_by_point[str(x_val)] = q_obs.tolist()
                print(f"    x={x_val:+.1f}: n_stat={vals.size}, "
                      f"stat_fail={stat_fail[j]}, KS={ks:.4f}, CvM={cvm:.4f}")
                print(f"      q_obs={np.array2string(q_obs, precision=3)}")
                print(f"      q_chi2={np.array2string(q_theory, precision=3)}")

            cfg["calibration"] = {
                "ks_by_x": {str(x): float(k) if np.isfinite(k) else np.nan
                            for x, k in zip(test_x1, ks_by_point)},
                "cvm_by_x": {str(x): float(c) if np.isfinite(c) else np.nan
                             for x, c in zip(test_x1, cvm_by_point)},
                "stat_fail_by_x": {str(x): int(sf)
                                   for x, sf in zip(test_x1, stat_fail)},
                "quantile_levels": q_levels.tolist(),
                "quantiles_obs_by_x": q_obs_by_point,
                "quantiles_chi2_df1": q_theory.tolist(),
                "ks_mean": (float(np.nanmean(np.asarray(ks_by_point, dtype=float)))
                            if np.any(np.isfinite(np.asarray(ks_by_point, dtype=float)))
                            else np.nan),
                "cvm_mean": (float(np.nanmean(np.asarray(cvm_by_point, dtype=float)))
                             if np.any(np.isfinite(np.asarray(cvm_by_point, dtype=float)))
                             else np.nan),
            }
            results.append(cfg)

    print()
    print("=== Phase 2 acceptance trend check (calibration vs n) ===")
    for M in M_grid:
        sub = sorted([r for r in results if r["M"] == M], key=lambda z: z["n"])
        n_vals = np.array([r["n"] for r in sub], dtype=float)
        ks_vals = np.array([r["calibration"]["ks_mean"] for r in sub], dtype=float)
        cvm_vals = np.array([r["calibration"]["cvm_mean"] for r in sub], dtype=float)
        ks_slope = (float(np.polyfit(n_vals, ks_vals, deg=1)[0])
                    if len(n_vals) >= 2 and np.all(np.isfinite(ks_vals))
                    else np.nan)
        cvm_slope = (float(np.polyfit(n_vals, cvm_vals, deg=1)[0])
                     if len(n_vals) >= 2 and np.all(np.isfinite(cvm_vals))
                     else np.nan)
        print(f"  M={M}: KS slope vs n = {ks_slope:.6e}, "
              f"CvM slope vs n = {cvm_slope:.6e}, "
              f"decreasing={bool((ks_slope < 0) and (cvm_slope < 0))}")

    return results


def _phase2_truth_stat_worker(task):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    n = int(task["n"])
    trial_idx = int(task["trial_idx"])
    test_x1 = task["test_x1"]
    base_seed = int(task["base_seed"])
    d_in = int(task["d_in"])
    h1 = int(task["h1"])
    h2 = int(task["h2"])
    sigma = float(task["sigma"])
    ridge = float(task["ridge"])
    adjoint_solver = task["adjoint_solver"]
    trunc_tau = float(task["trunc_tau"])
    activation = task["activation"]
    outer_mode = task["outer_mode"]
    max_refit_iter = int(task["max_refit_iter"])
    refit_grad_tol = float(task["refit_grad_tol"])
    theta_true = torch.as_tensor(task["theta_true"], dtype=torch.double)

    n_pts = len(test_x1)
    n_methods = len(TRUTH_STAT_METHODS)
    stats = np.full((n_methods, n_pts), np.nan, dtype=np.float64)
    diag = {
        "profile_gap_abs": np.zeros((n_methods, n_pts), dtype=np.float64),
        "weighted_score_norm": np.zeros((n_methods, n_pts), dtype=np.float64),
        "theta_step_norm": np.zeros((n_methods, n_pts), dtype=np.float64),
        "max_weight": np.zeros((n_methods, n_pts), dtype=np.float64),
        "ess": np.zeros((n_methods, n_pts), dtype=np.float64),
        "diag_count": np.zeros((n_methods, n_pts), dtype=np.int64),
        "completed_stages": np.zeros((n_methods, n_pts), dtype=np.int64),
    }

    seed = base_seed + 1_000_000 * n + 10_000 * int(task["M"]) + trial_idx
    X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                         n=n, sigma=sigma, activation=activation,
                         input_dist="uniform_box", input_box=5.0)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 12345,
                            activation=activation)

    for j, x_val in enumerate(test_x1):
        x_star = axis_point(float(x_val), d_in=d_in)
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                    activation=activation))

        for m_idx, (_, variant, n_relin) in enumerate(TRUTH_STAT_METHODS):
            try:
                if n_relin == 0:
                    base = compute_ifel_pseudovalues(
                        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                        variant=variant, ridge=ridge,
                        adjoint_solver=adjoint_solver, trunc_tau=trunc_tau,
                        activation=activation, center=True)
                    v = base["v"].detach().cpu().numpy()
                    if outer_mode == "el_then_ael":
                        res = el_ratio_mean_1d(v, psi_true, mode="el")
                        if not res["success"]:
                            res = el_ratio_mean_1d(v, psi_true, mode="ael")
                    else:
                        res = el_ratio_mean_1d(v, psi_true, mode=outer_mode)
                    if res["success"] and np.isfinite(res["stat"]):
                        stats[m_idx, j] = float(res["stat"])
                else:
                    tr_out = ifel_tr_stat_at_psi(
                        theta_hat, X, y, x_star, psi_true, sigma, d_in, h1, h2,
                        variant=variant, ridge=ridge, n_relin=n_relin,
                        outer_mode=outer_mode, inner_mode="el",
                        adjoint_solver=adjoint_solver, trunc_tau=trunc_tau,
                        activation=activation, max_refit_iter=max_refit_iter,
                        refit_grad_tol=refit_grad_tol)
                    if tr_out["success"] and np.isfinite(tr_out["stat"]):
                        stats[m_idx, j] = float(tr_out["stat"])

                    stages = tr_out["stages"]
                    if stages:
                        last = stages[-1]
                        diag["profile_gap_abs"][m_idx, j] = abs(last["profile_gap"])
                        diag["weighted_score_norm"][m_idx, j] = (
                            last["pseudo"]["weighted_score_norm"])
                        diag["theta_step_norm"][m_idx, j] = last["theta_step_norm"]
                        diag["max_weight"][m_idx, j] = last["max_weight"]
                        diag["ess"][m_idx, j] = last["ess"]
                        diag["diag_count"][m_idx, j] = 1
                        diag["completed_stages"][m_idx, j] = tr_out["n_relin_completed"]
            except Exception:
                continue

    return {"stats": stats, "diag": diag}


def phase2_truth_stat_relinearization(
        n_grid=(120, 200), M_grid=(400,), test_x1=(-2.0, -0.5, 1.5, 2.5),
        base_seed=0, d_in=1, h1=2, h2=2, sigma=0.40, ridge=1e-10,
        n_jobs=16, activation=DEFAULT_ACTIVATION, adjoint_solver="ridge",
        trunc_tau=1e-8, outer_mode="el", max_refit_iter=200,
        refit_grad_tol=1e-12):
    theta_true = fit_teacher(d_in, h1, h2, seed=base_seed, activation=activation,
                             input_dist="uniform_box", input_box=5.0)
    n_jobs_eff = min(int(max(1, n_jobs)), int(os.cpu_count() or 1), 16)
    q_levels = np.array([0.50, 0.90, 0.95, 0.99], dtype=float)
    q_theory = chi2.ppf(q_levels, df=1)
    cutoff_95 = float(chi2.ppf(0.95, df=1))
    results = []

    for M in M_grid:
        for n in n_grid:
            n_pts = len(test_x1)
            n_methods = len(TRUTH_STAT_METHODS)
            stat_true = [[[] for _ in range(n_pts)] for _ in range(n_methods)]
            stat_fail = np.zeros((n_methods, n_pts), dtype=int)
            diag_sums = {
                "profile_gap_abs": np.zeros((n_methods, n_pts), dtype=np.float64),
                "weighted_score_norm": np.zeros((n_methods, n_pts), dtype=np.float64),
                "theta_step_norm": np.zeros((n_methods, n_pts), dtype=np.float64),
                "max_weight": np.zeros((n_methods, n_pts), dtype=np.float64),
                "ess": np.zeros((n_methods, n_pts), dtype=np.float64),
                "diag_count": np.zeros((n_methods, n_pts), dtype=np.int64),
                "completed_stages": np.zeros((n_methods, n_pts), dtype=np.int64),
            }

            theta_true_np = theta_true.detach().cpu().numpy()
            tasks = []
            for m in range(M):
                tasks.append({
                    "trial_idx": m,
                    "M": int(M),
                    "n": int(n),
                    "test_x1": tuple(float(v) for v in test_x1),
                    "base_seed": int(base_seed),
                    "d_in": int(d_in),
                    "h1": int(h1),
                    "h2": int(h2),
                    "sigma": float(sigma),
                    "ridge": float(ridge),
                    "adjoint_solver": adjoint_solver,
                    "trunc_tau": float(trunc_tau),
                    "activation": activation,
                    "outer_mode": outer_mode,
                    "max_refit_iter": int(max_refit_iter),
                    "refit_grad_tol": float(refit_grad_tol),
                    "theta_true": theta_true_np,
                })

            n_workers = min(n_jobs_eff, M)
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                pbar = tqdm(total=M, desc=f"TruthStat n={n}, M={M}")
                for done, out in enumerate(
                        pool.imap_unordered(_phase2_truth_stat_worker, tasks,
                                            chunksize=1), start=1):
                    stats = out["stats"]
                    for m_idx in range(n_methods):
                        for j in range(n_pts):
                            sval = stats[m_idx, j]
                            if np.isfinite(sval):
                                stat_true[m_idx][j].append(float(sval))
                            else:
                                stat_fail[m_idx, j] += 1
                    for key in diag_sums:
                        diag_sums[key] += out["diag"][key]
                    pbar.update(1)
                    pbar.set_postfix(done=done)
                pbar.close()

            cfg = {
                "n": int(n),
                "M": int(M),
                "test_x1": list(test_x1),
                "outer_mode": outer_mode,
                "methods": {},
            }

            print()
            print(f"=== Phase 2 truth-stat summary: n={n}, M={M}, outer={outer_mode} ===")
            for m_idx, (name, _, n_relin) in enumerate(TRUTH_STAT_METHODS):
                print(f"  {name}:")
                method_cfg = {"n_relin": int(n_relin), "by_x": {}}
                for j, x_val in enumerate(test_x1):
                    vals = np.asarray(stat_true[m_idx][j], dtype=float)
                    if vals.size == 0:
                        ks = np.nan
                        cvm = np.nan
                        q_obs = np.full_like(q_levels, np.nan, dtype=float)
                        acc95 = np.nan
                        mean_stat = np.nan
                    else:
                        q_obs = np.quantile(vals, q_levels)
                        acc95 = float(np.mean(vals <= cutoff_95))
                        mean_stat = float(np.mean(vals))
                        if vals.size < 10:
                            ks = np.nan
                            cvm = np.nan
                        else:
                            ks = float(kstest(vals, "chi2", args=(1,)).statistic)
                            cvm = float(cramervonmises(vals, chi2(df=1).cdf).statistic)

                    diag_count = int(diag_sums["diag_count"][m_idx, j])
                    diag_entry = {
                        "mean_abs_profile_gap": (
                            float(diag_sums["profile_gap_abs"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                        "mean_weighted_score_norm": (
                            float(diag_sums["weighted_score_norm"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                        "mean_theta_step_norm": (
                            float(diag_sums["theta_step_norm"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                        "mean_max_weight": (
                            float(diag_sums["max_weight"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                        "mean_ess": (
                            float(diag_sums["ess"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                        "mean_completed_stages": (
                            float(diag_sums["completed_stages"][m_idx, j] / diag_count)
                            if diag_count > 0 else np.nan),
                    }

                    print(f"    x={x_val:+.1f}: n_stat={vals.size}, fail={stat_fail[m_idx, j]}, "
                          f"mean={mean_stat:.4f}, acc95={acc95:.3f}, "
                          f"KS={ks:.4f}, CvM={cvm:.4f}")
                    print(f"      q_obs={np.array2string(q_obs, precision=3)}")
                    print(f"      q_chi2={np.array2string(q_theory, precision=3)}")
                    if n_relin > 0:
                        print(f"      |gap|={diag_entry['mean_abs_profile_gap']:.4e}, "
                              f"||sum p g||={diag_entry['mean_weighted_score_norm']:.4e}, "
                              f"step={diag_entry['mean_theta_step_norm']:.4e}, "
                              f"max_w={diag_entry['mean_max_weight']:.4f}, "
                              f"ESS={diag_entry['mean_ess']:.2f}")

                    method_cfg["by_x"][str(x_val)] = {
                        "n_stat": int(vals.size),
                        "stat_fail": int(stat_fail[m_idx, j]),
                        "mean_stat": mean_stat,
                        "accept_95": acc95,
                        "ks": ks,
                        "cvm": cvm,
                        "quantiles_obs": q_obs.tolist(),
                        "quantiles_chi2_df1": q_theory.tolist(),
                        "diagnostics": diag_entry,
                    }
                cfg["methods"][name] = method_cfg
            results.append(cfg)

    return results


# ── Coverage studies ───────────────────────────────────────────────────

def coverage_study(M=500, d_in=1, h1=2, h2=2, sigma=0.40,
                   n=120, alpha=0.05, base_seed=0,
                   input_dist="uniform_box", input_box=5.0,
                   exclude_band=False, band=(1.0, 2.0),
                   activation=DEFAULT_ACTIVATION,
                   bread_mode="gauss_newton", stabilize="sigma_first"):
    theta_true = fit_teacher(d_in, h1, h2, activation=activation,
                             input_dist=input_dist, input_box=input_box)
    x_star = default_x_star(d_in)
    nominal = 1.0 - alpha
    covered = 0
    running_coverage = np.empty(M)
    pbar = tqdm(range(M), desc="Coverage study")

    for m in pbar:
        seed = base_seed + m
        X, y = generate_data(
            theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2, n=n, sigma=sigma,
            activation=activation, input_dist=input_dist, input_box=input_box,
            exclude_band=exclude_band, band=band)
        theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M,
                                activation=activation)
        _, _, geom = empirical_godambe(
            theta_hat, X, y, sigma, d_in, h1, h2,
            bread_mode=bread_mode, activation=activation,
            stabilize=stabilize, return_geometry=True)
        ci = output_ci_linearized(
            theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
            activation=activation, alpha=alpha)
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                    activation=activation))
        if ci["ci"][0] <= psi_true <= ci["ci"][1]:
            covered += 1
        running_coverage[m] = covered / (m + 1)
        pbar.set_postfix(coverage=f"{running_coverage[m]:.3f}")

    emp_cov = running_coverage[-1]
    se = math.sqrt(emp_cov * (1 - emp_cov) / M)
    print()
    print(f"=== Coverage study  (M = {M}, n = {n}, alpha = {alpha}) ===")
    print(f"  x_star       : {x_star.tolist()}")
    print(f"  nominal      : {nominal:.2f}")
    print(f"  empirical    : {emp_cov:.3f}  (SE = {se:.3f})")
    print(f"  covered      : {covered} / {M}")

    trials = np.arange(1, M + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(trials, running_coverage, "C0-", linewidth=1.5)
    ax.axhline(nominal, color="r", linestyle="--", linewidth=1,
               label=f"Nominal ({nominal:.0%})")
    binom_se = np.sqrt(nominal * (1 - nominal) / trials)
    ax.fill_between(trials, nominal - 2 * binom_se, nominal + 2 * binom_se,
                    color="r", alpha=0.1, label=r"$\pm\,2\,$SE (binomial)")
    ax.set_xlabel("Number of trials")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Coverage convergence  (n={n}, nominal={nominal:.0%})")
    ax.legend()
    ax.set_ylim(0.7, 1.05)
    fig.tight_layout()
    plt.show()

    return emp_cov, se


def coverage_compare(M=200, d_in=1, h1=2, h2=2, sigma=0.40,
                     n=120, alpha=0.05, base_seed=0,
                     bread_mode="gauss_newton", stabilize="sigma_first",
                     input_dist="uniform_box", input_box=5.0,
                     exclude_band=False, band=(1.0, 2.0),
                     activation=DEFAULT_ACTIVATION):
    import time
    theta_true = fit_teacher(d_in, h1, h2, activation=activation,
                             input_dist=input_dist, input_box=input_box)
    test_x1 = [-0.5, 1.5]
    test_points = [axis_point(v, d_in=d_in) for v in test_x1]
    n_pts = len(test_points)

    methods = ["linearized", "plugin"]
    n_methods = len(methods)
    nominal = 1.0 - alpha
    covered = np.zeros((n_methods, n_pts), dtype=int)
    method_time = np.zeros(n_methods)
    t0 = time.perf_counter()
    pbar = tqdm(range(M), desc="Coverage MC")
    for m_idx in pbar:
        seed = base_seed + m_idx
        X, y = generate_data(
            theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2, n=n, sigma=sigma,
            activation=activation, input_dist=input_dist, input_box=input_box,
            exclude_band=exclude_band, band=band)
        theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M,
                                activation=activation)
        _, _, geom = empirical_godambe(
            theta_hat, X, y, sigma, d_in, h1, h2,
            bread_mode=bread_mode, activation=activation,
            stabilize=stabilize, return_geometry=True)
        ci_cache = {}
        for j, x_star in enumerate(test_points):
            psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                        activation=activation))
            for i, method in enumerate(methods):
                mt0 = time.perf_counter()
                res = output_ci_linearized(
                    theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                    activation=activation, alpha=alpha, method=method,
                    cache=ci_cache)
                method_time[i] += time.perf_counter() - mt0
                lo, hi = res["ci"]
                if lo <= psi_true <= hi:
                    covered[i, j] += 1
        lin_cov = covered[0, 0] / (m_idx + 1)
        pbar.set_postfix(lin_cov=f"{lin_cov:.3f}", trial=m_idx + 1)

    elapsed = time.perf_counter() - t0
    print()
    print(f"=== Coverage comparison (M={M}, n={n}, alpha={alpha}, "
          f"nominal={nominal:.0%}) ===")
    print(f"    Total time: {elapsed:.1f}s ({elapsed/M:.2f}s/trial)")
    print()
    header = f"{'method':>14s}"
    for v in test_x1:
        header += f"  x1={v:+5.1f}"
    header += "     avg     time"
    print(header)
    print("-" * len(header))
    for i, method in enumerate(methods):
        row = f"{method:>14s}"
        covs = []
        for j in range(n_pts):
            c = covered[i, j] / M
            se = math.sqrt(c * (1 - c) / M)
            row += f"  {c:.3f}±{se:.2f}"
            covs.append(c)
        row += f"   {np.mean(covs):.3f}"
        row += f"  {method_time[i]:7.1f}s"
        print(row)
    print()
    print(f"  Nominal coverage: {nominal:.2f}")


# ── Demos & comparisons ───────────────────────────────────────────────

def run_demo(seed=123, cfg=DemoConfig()):
    d_in, h1, h2 = cfg.d_in, cfg.h1, cfg.h2
    sigma, n = cfg.sigma, cfg.n
    p = n_params(d_in, h1, h2)

    theta_true = fit_teacher(d_in, h1, h2, activation=cfg.activation,
                             input_dist=cfg.input_dist, input_box=cfg.input_box)
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2, n=n, sigma=sigma,
        activation=cfg.activation, input_dist=cfg.input_dist,
        input_box=cfg.input_box, exclude_band=cfg.exclude_band, band=cfg.band)
    theta_hat, fit_info = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 1,
                                       activation=cfg.activation,
                                       return_info=True)
    print(f"  fit_student: grad_norm={fit_info['grad_norm']:.3e}, "
          f"converged={fit_info['converged']}, n_evals={fit_info['n_evals']}")
    A_hat, B_hat, geom = empirical_godambe(
        theta_hat, X, y, sigma, d_in, h1, h2,
        ridge=cfg.ridge, bread_mode=cfg.bread_mode,
        activation=cfg.activation, stabilize=cfg.stabilize,
        return_geometry=True)

    x_star = default_x_star(d_in)
    all_methods = ["linearized", "plugin"]
    ci_cache = {}
    ci_results = {}
    for method in all_methods:
        ci_results[method] = output_ci_linearized(
            theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
            activation=cfg.activation, alpha=cfg.alpha, method=method,
            cache=ci_cache)

    # IFEL CI at x_star
    ifel_ci_out = ifel_ci(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        alpha=cfg.alpha, variant=cfg.ifel_variant, ridge=1e-10,
        adjoint_solver=cfg.ifel_solver, trunc_tau=cfg.ifel_trunc_tau,
        el_mode="el_then_ael", activation=cfg.activation)
    ci_results["ifel"] = ifel_ci_out

    # Score-Hessian IFEL as a diagnostic baseline.
    ifel_ci_score = ifel_ci(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        alpha=cfg.alpha, variant="score", ridge=1e-10,
        adjoint_solver="ridge", el_mode="el_then_ael",
        activation=cfg.activation)

    ci_out = ci_results["linearized"]
    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                activation=cfg.activation))
    rel_info_gap = float(torch.linalg.norm(A_hat - B_hat) /
                         max(float(torch.linalg.norm(B_hat)), 1e-16))

    print("=== Tiny neural-net Godambe CI demo ===")
    print(f"architecture: {d_in} -> {h1} -> {h2} -> 1 (with biases)")
    print(f"activation: {cfg.activation}")
    print(f"n = {n}, sigma = {sigma}, p = {p}")
    print(f"regime: {'stress' if cfg.exclude_band else 'regular'}")
    print(f"IFEL main variant       : {cfg.ifel_variant} ({cfg.ifel_solver})")
    print()
    eigs_B = torch.linalg.eigvalsh(B_hat)
    cond_J = float(torch.sqrt(eigs_B.max() / eigs_B.clamp(min=1e-30).min()))
    print(f"train MSE               : {float(torch.mean((batch_outputs(theta_hat, X, d_in, h1, h2, activation=cfg.activation) - y) ** 2)):.6f}")
    print(f"relative info gap       : {rel_info_gap:.6f}")
    print(f"cond(J)                 : {cond_J:.2e}")
    print()
    print(f"x_star                  : {x_star.tolist()}")
    print(f"true output             : {psi_true:.6f}")
    print(f"fitted output           : {ci_out['psi_hat']:.6f}")
    print(f"linearized variance     : {ci_out['var_from_sandwich']:.6e}")
    print()
    for method in all_methods:
        lo, hi = ci_results[method]["ci"]
        cov = lo <= psi_true <= hi
        print(f"  {method:12s} CI: ({lo:.6f}, {hi:.6f})  "
              f"width={hi-lo:.6f}  covered={cov}")
    # IFEL
    glo, ghi = ifel_ci_out["ci"]
    gcov = glo <= psi_true <= ghi
    print(f"  {'ifel':12s} CI: ({glo:.6f}, {ghi:.6f})  "
          f"width={ghi-glo:.6f}  covered={gcov}")
    slo, shi = ifel_ci_score["ci"]
    scov = slo <= psi_true <= shi
    print(f"  {'ifel-score':12s} CI: ({slo:.6f}, {shi:.6f})  "
          f"width={shi-slo:.6f}  covered={scov}")

    stationarity_diagnostic(
        theta_hat, X, y, sigma, d_in, h1, h2,
        activation=cfg.activation, probe_eps=1e-3)

    spectral_diagnostics(theta_hat, X, y, sigma, d_in, h1, h2, geom,
                         ci_out, x_star, activation=cfg.activation,
                         bread_mode=cfg.bread_mode)

    # Score-balance diagnostic at a few query points
    diag_points = [axis_point(v, d_in=d_in) for v in [-4.0, -2.0, 0.0, 2.0, 4.0]]
    score_balance_diagnostic(theta_hat, X, y, sigma, d_in, h1, h2,
                             diag_points, variant=cfg.ifel_variant,
                             ridge=1e-10, adjoint_solver=cfg.ifel_solver,
                             trunc_tau=cfg.ifel_trunc_tau,
                             activation=cfg.activation)
    score_balance_diagnostic(theta_hat, X, y, sigma, d_in, h1, h2,
                             diag_points, variant="score",
                             ridge=1e-10, adjoint_solver="ridge",
                             activation=cfg.activation)

    if d_in == 2:
        plot_3d_interactive(theta_true, theta_hat, geom, None,
                            X, y, d_in, h1, h2, sigma,
                            activation=cfg.activation)
        plt.show()
        return

    if d_in == 1:
        x_plot = torch.linspace(-cfg.input_box, cfg.input_box, 250).unsqueeze(1)
        y_true = batch_outputs(theta_true, x_plot, d_in, h1, h2,
                               activation=cfg.activation).detach().numpy()
        y_hat = batch_outputs(theta_hat, x_plot, d_in, h1, h2,
                              activation=cfg.activation).detach().numpy()

        method_colors = {"linearized": "C0", "plugin": "C1", "ifel": "C2"}
        bands = {}
        plot_cache = {}
        for method in all_methods:
            lo = np.empty_like(y_hat)
            hi = np.empty_like(y_hat)
            for i in range(x_plot.shape[0]):
                res = output_ci_linearized(
                    theta_hat, x_plot[i], geom, d_in=d_in, h1=h1, h2=h2,
                    activation=cfg.activation, alpha=cfg.alpha,
                    method=method, cache=plot_cache)
                lo[i], hi[i] = res["ci"]
            bands[method] = (lo, hi)

        # IFEL band
        ifel_lo = np.empty_like(y_hat)
        ifel_hi = np.empty_like(y_hat)
        for i in range(x_plot.shape[0]):
            gc = ifel_ci(
                theta_hat, X, y, x_plot[i], sigma, d_in, h1, h2,
                alpha=cfg.alpha, variant=cfg.ifel_variant, ridge=1e-10,
                adjoint_solver=cfg.ifel_solver, trunc_tau=cfg.ifel_trunc_tau,
                el_mode="el_then_ael", activation=cfg.activation)
            ifel_lo[i], ifel_hi[i] = gc["ci"]
        bands["ifel"] = (ifel_lo, ifel_hi)
        all_methods_plot = all_methods + ["ifel"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(X[:, 0].numpy(), y.numpy(), s=12, alpha=0.35,
                   color="gray", label="train")
        ax.plot(x_plot[:, 0].numpy(), y_true, "r-", lw=2, label="true")
        ax.plot(x_plot[:, 0].numpy(), y_hat, "k--", lw=2, label="fit")

        fill_artists = {}
        for method in all_methods_plot:
            lo, hi = bands[method]
            poly = ax.fill_between(x_plot[:, 0].numpy(), lo, hi,
                                   color=method_colors[method], alpha=0.15,
                                   label=method)
            fill_artists[method] = poly

        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title("1D teacher/student fit — CI methods")
        ax.legend(loc="upper left")

        plt.subplots_adjust(left=0.22)
        rax = plt.axes([0.01, 0.3, 0.18, 0.35])
        labels = list(all_methods_plot)
        actives = [True] * len(labels)
        check = CheckButtons(rax, labels, actives)
        for lbl, method in zip(check.labels, labels):
            lbl.set_color(method_colors[method])

        def _update_ylim():
            ymin, ymax = float('inf'), float('-inf')
            ymin = min(ymin, y_true.min(), y_hat.min())
            ymax = max(ymax, y_true.max(), y_hat.max())
            for method, poly in fill_artists.items():
                if poly.get_visible():
                    lo, hi = bands[method]
                    ymin = min(ymin, lo.min())
                    ymax = max(ymax, hi.max())
            pad = 0.05 * (ymax - ymin) if ymax > ymin else 0.1
            ax.set_ylim(ymin - pad, ymax + pad)

        _update_ylim()

        def toggle(label):
            fill_artists[label].set_visible(not fill_artists[label].get_visible())
            _update_ylim()
            fig.canvas.draw_idle()

        check.on_clicked(toggle)
        plt.show()


def compare_methods(seed=123, activation=DEFAULT_ACTIVATION):
    import time
    d_in, h1, h2 = 1, 2, 2
    sigma = 0.40
    theta_true = fit_teacher(d_in, h1, h2, activation=activation)
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2, n=120, sigma=sigma,
        activation=activation, input_dist="uniform_box", input_box=5.0,
        exclude_band=False)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 1,
                            activation=activation)
    _, _, geom = empirical_godambe(
        theta_hat, X, y, sigma, d_in, h1, h2,
        bread_mode="gauss_newton", activation=activation,
        stabilize="sigma_first", return_geometry=True)
    ci_cache = {}

    test_x1 = [-2.0, -0.5, 0.75, 1.5, 2.5]
    test_points = [axis_point(v, d_in=d_in) for v in test_x1]
    all_methods = ["linearized", "plugin"]

    print(f"{'x1':>6s}  {'psi_hat':>8s}  {'psi_true':>8s}", end="")
    for m in all_methods:
        print(f"  {m:>22s}", end="")
    print()
    print("-" * (18 + 24 * len(all_methods)))

    for x_star in test_points:
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                    activation=activation))
        res0 = output_ci_linearized(
            theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
            activation=activation, method="linearized", cache=ci_cache)
        row = (f"{float(x_star[0]):6.2f}  {res0['psi_hat']:8.4f}  "
               f"{psi_true:8.4f}")
        for m in all_methods:
            res = output_ci_linearized(
                theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, method=m, cache=ci_cache)
            lo, hi = res["ci"]
            row += f"  ({lo:9.4f},{hi:8.4f})"
        print(row)

    print()
    print("=== Timing (5 points) ===")
    for name in all_methods:
        t0 = time.perf_counter()
        for x_star in test_points:
            output_ci_linearized(
                theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, method=name, cache=ci_cache)
        elapsed = time.perf_counter() - t0
        print(f"  {name:12s}  {elapsed:.3f}s")


def show_teachers(K=10, d_in=1, h1=2, h2=2,
                  sweep_range=(-5.0, 5.0), n_surf=200, base_seed=42,
                  input_dist="uniform_box", input_box=5.0,
                  activation=DEFAULT_ACTIVATION):
    from optimizers import _teacher_target

    ncols = min(K, 5)
    nrows = math.ceil(K / ncols)
    fig = plt.figure(figsize=(4 * ncols, 3.5 * nrows))
    fig.suptitle(f"{K} teacher fits (d_in={d_in}, target=sin(mean(x)))",
                 fontsize=14)

    if d_in == 1:
        x = np.linspace(sweep_range[0], sweep_range[1], n_surf)
        x_t = torch.from_numpy(x).reshape(-1, 1)
        y_target = _teacher_target(x_t).numpy()
        for k in range(K):
            theta = fit_teacher(d_in=d_in, h1=h1, h2=h2, seed=base_seed + k,
                                activation=activation, input_dist=input_dist,
                                input_box=input_box)
            y = batch_outputs(theta, x_t, d_in, h1, h2,
                              activation=activation).detach().numpy()
            ax = fig.add_subplot(nrows, ncols, k + 1)
            ax.plot(x, y_target, "r--", lw=1.2, label="target")
            ax.plot(x, y, color="C0", lw=1.8, label="teacher")
            ax.set_title(f"seed={base_seed + k}", fontsize=9)
            ax.set_xlabel("x", fontsize=8)
            ax.set_ylabel("f(x)", fontsize=8)
            ax.tick_params(labelsize=7)
            if k == 0:
                ax.legend(fontsize=7)
        plt.tight_layout()
        plt.show()
        return

    if d_in == 2:
        s1 = np.linspace(sweep_range[0], sweep_range[1], n_surf)
        s2 = np.linspace(sweep_range[0], sweep_range[1], n_surf)
        S1, S2 = np.meshgrid(s1, s2)
        for k in range(K):
            theta = fit_teacher(d_in=d_in, h1=h1, h2=h2, seed=base_seed + k,
                                activation=activation, input_dist=input_dist,
                                input_box=input_box)
            Z = np.empty_like(S1)
            for ii in range(n_surf):
                for jj in range(n_surf):
                    xp = torch.tensor([s1[jj], s2[ii]])
                    Z[ii, jj] = float(net_output(theta, xp, d_in, h1, h2,
                                                 activation=activation))
            ax = fig.add_subplot(nrows, ncols, k + 1, projection="3d")
            ax.plot_surface(S1, S2, Z, cmap="coolwarm", alpha=0.8,
                            edgecolor="none")
            ax.set_title(f"seed={base_seed + k}", fontsize=9)
            ax.set_xlabel("x1", fontsize=7)
            ax.set_ylabel("x2", fontsize=7)
            ax.set_zlabel("f", fontsize=7)
            ax.tick_params(labelsize=6)
        plt.tight_layout()
        plt.show()
        return

    raise ValueError("show_teachers supports d_in=1 or d_in=2 only.")


# ── Sensitivity & ablation ────────────────────────────────────────────

def restart_sensitivity(K=20, d_in=1, h1=2, h2=2, sigma=0.40,
                        n=120, alpha=0.05, data_seed=42,
                        input_dist="uniform_box", input_box=5.0,
                        activation=DEFAULT_ACTIVATION,
                        bread_mode="gauss_newton", ridge=1e-8):
    theta_true = fit_teacher(d_in, h1, h2, activation=activation,
                             input_dist=input_dist, input_box=input_box)
    x_star = default_x_star(d_in)
    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                activation=activation))

    X, y = generate_data(theta_true, seed=data_seed, d_in=d_in, h1=h1, h2=h2,
                         n=n, sigma=sigma, activation=activation,
                         input_dist=input_dist, input_box=input_box)

    rows = []
    for k in tqdm(range(K), desc="restart sensitivity"):
        theta_hat = fit_student(X, y, sigma, d_in, h1, h2,
                                seed=k * 1000, n_restarts=1,
                                activation=activation)
        with torch.no_grad():
            mse = float(torch.mean(
                (batch_outputs(theta_hat, X, d_in, h1, h2,
                               activation=activation) - y) ** 2))
            psi_hat = float(net_output(theta_hat, x_star, d_in, h1, h2,
                                       activation=activation))

        A_raw, B_raw = _accumulate_bread_meat(
            theta_hat, X, y, sigma, d_in, h1, h2,
            bread_mode=bread_mode, activation=activation)
        evals_B = torch.linalg.eigvalsh(0.5 * (B_raw + B_raw.T))
        s_min_J = float(torch.sqrt(
            n * sigma ** 2 * evals_B.clamp(min=0.0).min()))
        cond_J = float(torch.sqrt(
            evals_B.max() / evals_B.clamp(min=1e-30).min()))

        _, _, geom, _ = _assemble_godambe(
            A_raw, B_raw, n, ridge=ridge, stabilize="sigma_first")
        evals_Sigma = torch.linalg.eigvalsh(geom.Sigma)
        lam_max_Sigma = float(evals_Sigma.max())

        ci_cache = {}
        res_lin = output_ci_linearized(
            theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
            activation=activation, alpha=alpha, method="linearized",
            cache=ci_cache)
        res_plug = output_ci_linearized(
            theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
            activation=activation, alpha=alpha, method="plugin",
            cache=ci_cache)

        rows.append({
            "seed": k * 1000, "mse": mse, "psi_hat": psi_hat,
            "s_min_J": s_min_J, "cond_J": cond_J,
            "lam_max_Sigma": lam_max_Sigma,
            "lin_width": res_lin["ci"][1] - res_lin["ci"][0],
            "plug_width": res_plug["ci"][1] - res_plug["ci"][0],
            "lin_lo": res_lin["ci"][0], "lin_hi": res_lin["ci"][1],
            "plug_lo": res_plug["ci"][0], "plug_hi": res_plug["ci"][1],
        })

    print()
    print(f"=== Restart Sensitivity  (K={K}, n={n}, ridge={ridge:.0e}, "
          f"alpha={alpha}) ===")
    print(f"    data_seed={data_seed}, x_star={x_star.tolist()}, "
          f"psi_true={psi_true:.4f}")
    print()
    header = (f"{'seed':>6s}  {'mse':>8s}  {'psi_hat':>8s}  "
              f"{'s_min(J)':>10s}  {'cond(J)':>10s}  {'lam_max(S)':>10s}  "
              f"{'lin_w':>10s}  {'plug_w':>10s}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['seed']:6d}  {r['mse']:8.5f}  {r['psi_hat']:8.4f}  "
              f"{r['s_min_J']:10.3e}  {r['cond_J']:10.3e}  "
              f"{r['lam_max_Sigma']:10.3e}  "
              f"{r['lin_width']:10.3e}  {r['plug_width']:10.3e}")

    print()
    for key in ["mse", "psi_hat", "s_min_J", "cond_J", "lam_max_Sigma",
                "lin_width", "plug_width"]:
        vals = [r[key] for r in rows]
        print(f"  {key:>14s}  median={np.median(vals):10.3e}  "
              f"min={min(vals):10.3e}  max={max(vals):10.3e}  "
              f"max/min={max(vals)/max(min(vals),1e-30):8.1f}")
    print()


def ridge_truncation_ablation(M=200, d_in=1, h1=2, h2=2, sigma=0.40,
                              n=120, alpha=0.05, base_seed=0,
                              input_dist="uniform_box", input_box=5.0,
                              activation=DEFAULT_ACTIVATION,
                              bread_mode="gauss_newton"):
    theta_true = fit_teacher(d_in, h1, h2, activation=activation,
                             input_dist=input_dist, input_box=input_box)
    x_star = default_x_star(d_in)
    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                activation=activation))

    settings = []
    for ridge in [1e-15, 1e-12, 1e-10, 1e-8, 1e-6]:
        settings.append(("ridge", ridge, "sigma_first", None))
    for tau in [1e-12, 1e-10, 1e-8, 1e-6]:
        settings.append(("trunc", tau, "truncated_svd", tau))
    n_settings = len(settings)

    lin_widths = [[] for _ in range(n_settings)]
    plug_widths = [[] for _ in range(n_settings)]
    lin_covered = [0] * n_settings
    plug_covered = [0] * n_settings
    lam_maxs = [[] for _ in range(n_settings)]
    s_mins_all = []

    pbar = tqdm(range(M), desc="ablation")
    for m in pbar:
        seed = base_seed + m
        X, y = generate_data(
            theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
            n=n, sigma=sigma, activation=activation,
            input_dist=input_dist, input_box=input_box)
        theta_hat = fit_student(X, y, sigma, d_in, h1, h2,
                                seed=seed + 10000, activation=activation)
        A_raw, B_raw = _accumulate_bread_meat(
            theta_hat, X, y, sigma, d_in, h1, h2,
            bread_mode=bread_mode, activation=activation)
        evals_B = torch.linalg.eigvalsh(0.5 * (B_raw + B_raw.T))
        s_min_J = float(torch.sqrt(
            n * sigma ** 2 * evals_B.clamp(min=0.0).min()))
        s_mins_all.append(s_min_J)

        for si, (label, param, stabilize_mode, trunc_tau) in enumerate(settings):
            ridge_use = param if label == "ridge" else 1e-15
            _, _, geom, _ = _assemble_godambe(
                A_raw, B_raw, n, ridge=ridge_use,
                stabilize=stabilize_mode, trunc_tau=trunc_tau)
            evals_Sigma = torch.linalg.eigvalsh(geom.Sigma)
            lam_maxs[si].append(float(evals_Sigma.max()))

            ci_cache = {}
            res_lin = output_ci_linearized(
                theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, alpha=alpha, method="linearized",
                cache=ci_cache)
            lo_l, hi_l = res_lin["ci"]
            lin_widths[si].append(hi_l - lo_l)
            if lo_l <= psi_true <= hi_l:
                lin_covered[si] += 1

            res_plug = output_ci_linearized(
                theta_hat, x_star, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, alpha=alpha, method="plugin",
                cache=ci_cache)
            lo_p, hi_p = res_plug["ci"]
            plug_widths[si].append(hi_p - lo_p)
            if lo_p <= psi_true <= hi_p:
                plug_covered[si] += 1

        pbar.set_postfix(trial=m + 1, s_min_J=f"{s_min_J:.2e}")

    results = []
    for si, (label, param, _, _) in enumerate(settings):
        setting_str = (f"ridge={param:.0e}" if label == "ridge"
                       else f"trunc tau={param:.0e}")
        results.append({
            "setting": setting_str,
            "lin_width": np.median(lin_widths[si]),
            "plug_width": np.median(plug_widths[si]),
            "lin_cov": lin_covered[si] / M,
            "plug_cov": plug_covered[si] / M,
            "lam_max_Sigma": np.median(lam_maxs[si]),
            "s_min_J": np.median(s_mins_all),
        })

    print()
    print(f"=== Ridge / Truncation Ablation  (M={M}, n={n}, alpha={alpha}) ===")
    print(f"    x_star={x_star.tolist()}, psi_true={psi_true:.4f}")
    print()
    header = (f"{'setting':>18s}  {'lin_width':>10s}  {'plug_width':>10s}  "
              f"{'lin_cov':>8s}  {'plug_cov':>8s}  "
              f"{'lam_max(S)':>10s}  {'s_min(J)':>10s}")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['setting']:>18s}  {r['lin_width']:10.3e}  "
              f"{r['plug_width']:10.3e}  "
              f"{r['lin_cov']:8.3f}  {r['plug_cov']:8.3f}  "
              f"{r['lam_max_Sigma']:10.3e}  {r['s_min_J']:10.3e}")
    print()


# ── CLI entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "coverage":
        M = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        coverage_study(M=M)
    elif len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare_methods()
    elif len(sys.argv) > 1 and sys.argv[1] == "coverage_compare":
        M = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        coverage_compare(M=M)
    elif len(sys.argv) > 1 and sys.argv[1] == "ablation":
        M = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        ridge_truncation_ablation(M=M)
    elif len(sys.argv) > 1 and sys.argv[1] == "restart_sensitivity":
        K = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        restart_sensitivity(K=K)
    elif len(sys.argv) > 1 and sys.argv[1] == "show_teachers":
        K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        show_teachers(K=K)
    elif len(sys.argv) > 1 and sys.argv[1] == "phase1":
        variant = sys.argv[2] if len(sys.argv) > 2 else "gauss_newton"
        phase1_local_linearization_validity(variant=variant)
    elif len(sys.argv) > 1 and sys.argv[1] == "phase2":
        mode = sys.argv[2] if len(sys.argv) > 2 else "full"
        variant = "gauss_newton"
        n_jobs = 16
        if len(sys.argv) > 3:
            if sys.argv[3] in ("score", "gauss_newton"):
                variant = sys.argv[3]
                n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
            else:
                n_jobs = int(sys.argv[3])
        if mode == "quick":
            phase2_wilks_calibration_and_coverage(
                n_grid=(80, 120), M_grid=(20,),
                test_x1=(-2.0, -0.5, 1.5, 2.5), n_jobs=n_jobs,
                variant=variant)
        else:
            phase2_wilks_calibration_and_coverage(
                n_grid=(80, 120, 200, 400), M_grid=(300, 500),
                test_x1=(-2.0, -0.5, 1.5, 2.5), n_jobs=n_jobs,
                variant=variant)
    elif len(sys.argv) > 1 and sys.argv[1] == "phase2_truth":
        mode = sys.argv[2] if len(sys.argv) > 2 else "quick"
        n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        if mode == "quick":
            phase2_truth_stat_relinearization(
                n_grid=(120,), M_grid=(40,),
                test_x1=(-2.0, -0.5, 1.5, 2.5), n_jobs=n_jobs,
                outer_mode="el")
        else:
            phase2_truth_stat_relinearization(
                n_grid=(120, 200), M_grid=(400,),
                test_x1=(-2.0, -0.5, 1.5, 2.5), n_jobs=n_jobs,
                outer_mode="el")
    elif len(sys.argv) > 1 and sys.argv[1] == "ifel_demo":
        variant = sys.argv[2] if len(sys.argv) > 2 else "gauss_newton"
        d_in, h1, h2 = 1, 2, 2
        sigma = 0.40
        seed = 123
        theta_true = fit_teacher(d_in, h1, h2, seed=seed,
                                 activation=DEFAULT_ACTIVATION)
        X, y = generate_data(
            theta_true, seed=seed + 1, d_in=d_in, h1=h1, h2=h2,
            n=120, sigma=sigma, activation=DEFAULT_ACTIVATION,
            input_dist="uniform_box", input_box=5.0)
        theta_hat = fit_student(
            X, y, sigma, d_in, h1, h2, seed=seed + 2,
            activation=DEFAULT_ACTIVATION)
        x_star = default_x_star(d_in)
        out = ifel_ci(
            theta_hat, X, y, x_star, sigma, d_in, h1, h2,
            alpha=0.05, variant=variant, ridge=1e-10,
            adjoint_solver="ridge",
            el_mode="el_then_ael", activation=DEFAULT_ACTIVATION)
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2,
                                    activation=DEFAULT_ACTIVATION))
        lo, hi = out["ci"]
        print("=== IFEL demo ===")
        print(f"variant     : {variant}")
        print(f"x_star      : {x_star.tolist()}")
        print(f"psi_true    : {psi_true:.6f}")
        print(f"psi_hat     : {out['psi_hat']:.6f}")
        print(f"v_mean      : {out['v_mean']:.6f}")
        print(f"IFEL CI     : ({lo:.6f}, {hi:.6f})")
        print(f"covered     : {lo <= psi_true <= hi}")
    else:
        run_demo()

"""Validation layers for IFEL.

Layer 0: Sanity checks (score root, center invariants, adjoint residual)
Layer 1: Local weighted-refit benchmark — validates Sigma p_i v_i ~ h_x(theta(p))
Layer 2: Adjoint-line EL — exact EL in 1D adjoint subspace vs IFEL
Layer 3: Coverage — in simulation.py
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from scipy.optimize import brentq
from tqdm import tqdm

from ifel_core import (
    n_params, net_output, batch_outputs, negloglik_batch,
    _score_matrix, _bread_matrix, _psi_grad_hess, _solve_ifel_adjoint,
    compute_ifel_pseudovalues, el_ratio_mean_1d, ifel_ci,
    _invert_stat_curve, DEFAULT_ACTIVATION,
)
from optimizers import fit_teacher, fit_student
from simulation import generate_data, default_x_star, DemoConfig


# ── IFEL kwargs bundle ────────────────────────────────────────────────

def _ifel_kw(variant, ridge, adjoint_solver, trunc_tau):
    """Bundle IFEL config into a dict for forwarding."""
    return dict(variant=variant, ridge=ridge,
                adjoint_solver=adjoint_solver, trunc_tau=trunc_tau)


# ── Helpers ────────────────────────────────────────────────────────────

def _setup_data(seed=123, n=120, sigma=0.40):
    """Fit teacher, generate data, fit student (with L-BFGS polish).

    Returns (cfg, theta_hat, X, y, x_star).
    fit_student now includes L-BFGS polish, so no separate polishing needed.
    """
    cfg = DemoConfig(n=n, sigma=sigma)
    theta_true = fit_teacher(cfg.d_in, cfg.h1, cfg.h2, seed=seed,
                             activation=cfg.activation)
    X, y = generate_data(theta_true, seed=seed, d_in=cfg.d_in,
                         h1=cfg.h1, h2=cfg.h2, n=n, sigma=sigma,
                         activation=cfg.activation)
    theta_hat, info = fit_student(X, y, sigma, cfg.d_in, cfg.h1, cfg.h2,
                                  seed=seed, n_restarts=3,
                                  activation=cfg.activation,
                                  return_info=True)
    G = _score_matrix(theta_hat, X, y, sigma, cfg.d_in, cfg.h1, cfg.h2,
                      cfg.activation)
    gbar_norm = float(G.mean(dim=0).norm())
    print(f"  fit_student: ||g_bar|| = {gbar_norm:.2e}  "
          f"(converged={info.get('converged', '?')})")
    x_star = default_x_star(cfg.d_in)
    return cfg, theta_hat, X, y, x_star


def _weighted_mle(theta_init, weights, X, y, sigma, d_in, h1, h2,
                  activation=DEFAULT_ACTIVATION, return_diagnostics=False):
    """Local weighted MLE starting from theta_init. Adam + L-BFGS.

    If return_diagnostics=True, returns (theta, diag_dict) with:
        score_residual: ||Sigma p_i g_i(theta_p)||
        displacement:   ||theta_p - theta_init||
        final_loss:     weighted NLL at theta_p
    """
    w = torch.as_tensor(weights, dtype=torch.double)
    w = w / w.sum()

    def wloss(th):
        preds = batch_outputs(th, X, d_in, h1, h2, activation)
        return 0.5 * torch.sum(w * (y - preds).pow(2)) / (sigma ** 2)

    theta = theta_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.01)
    for _ in range(2000):
        opt.zero_grad()
        loss = wloss(theta)
        loss.backward()
        opt.step()

    theta = theta.detach().clone().requires_grad_(True)
    lbfgs = torch.optim.LBFGS([theta], max_iter=200,
                                line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad()
        loss = wloss(theta)
        loss.backward()
        return loss
    lbfgs.step(closure)
    theta_out = theta.detach()

    if not return_diagnostics:
        return theta_out

    # Compute diagnostics
    G = _score_matrix(theta_out, X, y, sigma, d_in, h1, h2, activation)
    w_t = w.reshape(-1, 1)
    weighted_gbar = (w_t * G).sum(dim=0)
    diag = {
        "score_residual": float(weighted_gbar.norm()),
        "displacement": float((theta_out - theta_init).norm()),
        "final_loss": float(wloss(theta_out)),
    }
    return theta_out, diag


# ── Layer 0: Sanity checks ────────────────────────────────────────────

def layer0_checks(theta_hat, X, y, sigma, x_star,
                  d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                  variant="score", ridge=1e-10,
                  adjoint_solver="ridge", trunc_tau=1e-8,
                  center=False):
    """Print key invariants that should hold before running Layers 1-2."""
    theta_hat_t = theta_hat if isinstance(theta_hat, torch.Tensor) \
        else torch.as_tensor(theta_hat, dtype=torch.double)
    x_star_t = torch.as_tensor(x_star, dtype=torch.double)

    # Score root
    G = _score_matrix(theta_hat_t, X, y, sigma, d_in, h1, h2, activation)
    gbar = G.mean(dim=0)
    gbar_norm = float(gbar.norm())

    # IFEL pseudo-values (respect center parameter)
    ifel = compute_ifel_pseudovalues(
        theta_hat_t, X, y, x_star_t, sigma,
        d_in, h1, h2, activation=activation, center=center,
        **_ifel_kw(variant, ridge, adjoint_solver, trunc_tau))
    v = ifel["v"]
    psi_hat = ifel["psi_hat"]
    phi_bar = ifel["phi_bar"]
    s_x = ifel["s_x"]
    A = ifel["bread"]
    r_x = ifel["r_x"]

    # Center stat: use v.mean() as the EL center (correct for both cases)
    v_np = v.detach().cpu().numpy()
    v_mean = float(v_np.mean())
    el0 = el_ratio_mean_1d(v_np, v_mean, mode="el")
    ifel_stat_center = el0["stat"] if el0["success"] else np.inf

    # Submodel center stat: s_x^T g_i at theta_hat, test E[.]=0
    g_proj = (G @ s_x).detach()
    el_sub = el_ratio_mean_1d(g_proj, 0.0, mode="el")
    sub_stat_center = el_sub["stat"] if el_sub["success"] else np.inf

    # Adjoint residual: ||A s_x - r_x|| / ||r_x||
    adjoint_resid = float((A @ s_x - r_x).norm() / max(float(r_x.norm()), 1e-30))

    print("--- Layer 0: Sanity checks ---")
    print(f"  ||g_bar(theta_hat)||      = {gbar_norm:.2e}")
    print(f"  phi_bar(x*)               = {phi_bar:.2e}")
    print(f"  v_mean                    = {v_mean:.6f}")
    print(f"  psi_hat                   = {psi_hat:.6f}")
    print(f"  Lambda_IFEL(v_mean)       = {ifel_stat_center:.6f}")
    print(f"  Lambda_submodel(0)        = {sub_stat_center:.6f}")
    print(f"  ||A s_x - r_x||/||r_x||  = {adjoint_resid:.2e}")
    print(f"  ||s_x||                   = {float(s_x.norm()):.4f}")
    print(f"  variant={variant}, center={center}, "
          f"solver={adjoint_solver}")

    ok = (gbar_norm < 1e-2 and ifel_stat_center < 1.0
          and sub_stat_center < 1.0 and adjoint_resid < 0.1)
    if not ok:
        print("  WARNING: sanity checks indicate potential issues")
    return {"gbar_norm": gbar_norm, "phi_bar": phi_bar,
            "ifel_stat_center": ifel_stat_center,
            "sub_stat_center": sub_stat_center,
            "adjoint_resid": adjoint_resid,
            "psi_hat": psi_hat, "v_mean": v_mean, "ok": ok}


# ── Layer 1: Local weighted-refit benchmark ───────────────────────────

def local_refit_test(theta_hat, X, y, sigma, x_star,
                     d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                     variant="score", ridge=1e-10,
                     adjoint_solver="ridge", trunc_tau=1e-8,
                     center=False,
                     n_samples=50,
                     alpha_dirichlet_values=None,
                     seed=42, plot=True, verbose=True):
    """Validate IFEL linearization: Sigma p_i v_i ~ h_x(theta(p)).

    Also runs a designed-perturbation scaling test to show error is
    second-order in ||p - 1/n||.

    Returns diagnostics including per-sample weighted score residuals
    and displacements to disambiguate linearization vs optimizer error.
    """
    theta_hat_t = theta_hat if isinstance(theta_hat, torch.Tensor) \
        else torch.as_tensor(theta_hat, dtype=torch.double)
    x_star_t = torch.as_tensor(x_star, dtype=torch.double)
    n = X.shape[0]

    if alpha_dirichlet_values is None:
        alpha_dirichlet_values = [float(n), float(n) / 2, float(n) / 5]

    # IFEL pseudo-values
    ifel = compute_ifel_pseudovalues(
        theta_hat_t, X, y, x_star_t, sigma,
        d_in, h1, h2, activation=activation, center=center,
        **_ifel_kw(variant, ridge, adjoint_solver, trunc_tau))
    v = ifel["v"].detach().cpu().numpy()
    psi_hat = ifel["psi_hat"]

    if verbose:
        print(f"psi_hat = {psi_hat:.6f},  std(v) = {np.std(v):.6f}")
        print(f"variant={variant}, center={center}, "
              f"solver={adjoint_solver}")

    rng = np.random.RandomState(seed)
    all_results = {}

    for alpha_d in alpha_dirichlet_values:
        psi_linear, psi_actual = [], []
        weight_norms, score_resids, displacements = [], [], []

        if verbose:
            print(f"\nalpha_Dir = {alpha_d:.1f}  "
                  f"(E[||p-u||] ~ {1/np.sqrt(n * alpha_d):.4f})")

        for _ in tqdm(range(n_samples), desc=f"a={alpha_d:.0f}",
                      disable=not verbose):
            weights = rng.dirichlet(np.ones(n) * alpha_d)
            psi_linear.append(float(np.dot(weights, v)))
            theta_refit, diag = _weighted_mle(
                theta_hat_t, weights, X, y, sigma,
                d_in, h1, h2, activation, return_diagnostics=True)
            psi_actual.append(float(net_output(
                theta_refit, x_star_t, d_in, h1, h2, activation)))
            weight_norms.append(float(np.linalg.norm(weights - 1.0 / n)))
            score_resids.append(diag["score_residual"])
            displacements.append(diag["displacement"])

        psi_linear = np.array(psi_linear)
        psi_actual = np.array(psi_actual)
        weight_norms = np.array(weight_norms)
        score_resids = np.array(score_resids)
        displacements = np.array(displacements)
        errors = psi_actual - psi_linear

        res = {
            "psi_linear": psi_linear, "psi_actual": psi_actual,
            "weight_norms": weight_norms, "errors": errors,
            "score_resids": score_resids,
            "displacements": displacements,
            "max_error": float(np.max(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "correlation": float(np.corrcoef(psi_linear, psi_actual)[0, 1]),
            "median_score_resid": float(np.median(score_resids)),
            "median_displacement": float(np.median(displacements)),
        }
        all_results[alpha_d] = res

        if verbose:
            print(f"  max|err| = {res['max_error']:.6f}  "
                  f"RMSE = {res['rmse']:.6f}  "
                  f"corr = {res['correlation']:.6f}")
            print(f"  median ||w-score|| = {res['median_score_resid']:.2e}  "
                  f"median ||dtheta|| = {res['median_displacement']:.4f}")

    # ── Designed-perturbation scaling test ──
    q = rng.randn(n)
    q = q - q.mean()
    q = q / np.linalg.norm(q)
    u = np.ones(n) / n

    epsilons = np.logspace(-3, -1, 8)
    scaling_errors, scaling_score_resids = [], []
    for eps in epsilons:
        p_eps = u + eps * q
        if np.any(p_eps <= 0):
            scaling_errors.append(np.nan)
            scaling_score_resids.append(np.nan)
            continue
        p_eps = p_eps / p_eps.sum()
        psi_lin = float(np.dot(p_eps, v))
        theta_refit, diag = _weighted_mle(
            theta_hat_t, p_eps, X, y, sigma,
            d_in, h1, h2, activation, return_diagnostics=True)
        psi_act = float(net_output(
            theta_refit, x_star_t, d_in, h1, h2, activation))
        scaling_errors.append(abs(psi_act - psi_lin))
        scaling_score_resids.append(diag["score_residual"])
    scaling_errors = np.array(scaling_errors)
    scaling_score_resids = np.array(scaling_score_resids)
    all_results["scaling"] = {
        "epsilons": epsilons, "errors": scaling_errors,
        "score_resids": scaling_score_resids,
    }

    # Fit log-log slope
    valid = np.isfinite(scaling_errors) & (scaling_errors > 0)
    if valid.sum() >= 3:
        log_eps = np.log10(epsilons[valid])
        log_err = np.log10(scaling_errors[valid])
        slope_fit = float(np.polyfit(log_eps, log_err, 1)[0])
        all_results["scaling"]["slope"] = slope_fit
        med_resid = float(np.nanmedian(scaling_score_resids))
        if verbose:
            print(f"\nScaling test: log-log slope = {slope_fit:.2f} "
                  f"(expect ~2 for second-order)")
            print(f"  median optimizer ||w-score|| = {med_resid:.2e} "
                  f"(noise floor for scaling)")

    if plot:
        n_alpha = len(alpha_dirichlet_values)
        fig, axes = plt.subplots(1, n_alpha + 1,
                                 figsize=(4.5 * (n_alpha + 1), 4.5),
                                 squeeze=False)
        for j, alpha_d in enumerate(alpha_dirichlet_values):
            ax = axes[0, j]
            r = all_results[alpha_d]
            sc = ax.scatter(r["psi_linear"], r["psi_actual"],
                            s=20, alpha=0.6, c=r["weight_norms"],
                            cmap="viridis")
            lo = min(r["psi_linear"].min(), r["psi_actual"].min())
            hi = max(r["psi_linear"].max(), r["psi_actual"].max())
            margin = 0.05 * (hi - lo + 1e-8)
            ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
                    "r--", lw=1, label="y = x")
            ax.set_xlabel(r"$\sum p_i v_i$")
            ax.set_ylabel(r"$h_{x^*}(\theta(p))$")
            ax.set_title(f"a={alpha_d:.0f}, "
                         f"RMSE={r['rmse']:.5f}")
            ax.legend(fontsize=7)
            ax.set_aspect("equal")

        # Scaling plot
        ax_sc = axes[0, -1]
        if valid.sum() >= 2:
            ax_sc.loglog(epsilons[valid], scaling_errors[valid],
                         "ko-", ms=5, lw=1.5)
            # Reference slope-2 line
            ref = scaling_errors[valid][0] * (epsilons[valid]
                                              / epsilons[valid][0]) ** 2
            ax_sc.loglog(epsilons[valid], ref, "r--", lw=1,
                         label="slope 2 ref")
            ax_sc.set_xlabel(r"$\varepsilon$")
            ax_sc.set_ylabel(r"$|h_{x^*}(\theta(p)) - \sum p_i v_i|$")
            slope_str = f"{all_results['scaling'].get('slope', np.nan):.2f}"
            ax_sc.set_title(f"Scaling: slope={slope_str}")
            ax_sc.legend(fontsize=7)

        fig.suptitle(f"Layer 1: Local Refit  "
                     f"(variant={variant}, center={center}, "
                     f"solver={adjoint_solver})",
                     fontsize=11)
        plt.tight_layout()
        plt.savefig("local_refit.png", dpi=150, bbox_inches="tight")
        plt.show()

    return all_results


# ── Layer 2: Adjoint-line EL ──────────────────────────────────────────

def _find_beta(psi, theta_hat_np, u_np, x_star_t, d_in, h1, h2,
               activation, slope=None, beta_prev=0.0,
               max_dtheta=2.0):
    """Find beta such that h(x*; theta_hat + u * beta) = psi.

    Uses continuation: brackets around beta_prev (previous solution)
    with first-order slope to set the initial guess.
    Rejects solutions where ||u * beta|| > max_dtheta (remote roots).
    """
    u_norm = np.linalg.norm(u_np)

    def f(beta):
        theta_t = torch.as_tensor(theta_hat_np + u_np * beta,
                                  dtype=torch.double)
        return float(net_output(theta_t, x_star_t, d_in, h1, h2,
                                activation)) - psi

    # First-order estimate starting from beta_prev
    f_prev = f(beta_prev)
    if slope is not None and abs(slope) > 1e-30:
        beta0 = beta_prev + f_prev / (-slope)
    else:
        beta0 = beta_prev

    # Bracket around beta0
    eps = max(abs(beta0 - beta_prev) * 0.5, 1e-10)
    lo, hi = beta0 - eps, beta0 + eps
    f_lo, f_hi = f(lo), f(hi)

    for _ in range(50):
        if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi < 0:
            break
        eps *= 2.0
        lo = beta0 - eps
        hi = beta0 + eps
        if eps * u_norm > max_dtheta:
            return None
        f_lo, f_hi = f(lo), f(hi)
    else:
        return None

    beta = brentq(f, lo, hi, xtol=1e-14)
    if abs(beta) * u_norm > max_dtheta:
        return None
    return beta


def adjoint_line_el(theta_hat, X, y, sigma, x_star,
                    d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                    variant="score", ridge=1e-10,
                    adjoint_solver="ridge", trunc_tau=1e-8,
                    center=False,
                    n_grid=51, ci_halfwidths=1.5,
                    alpha=0.05, plot=True, verbose=True):
    """Local adjoint-line EL vs IFEL.

    For each psi on a grid:
      - Find beta* such that h(x*; theta_hat + s_x * beta*) = psi
      - Compute projected score: g_tilde_i = s_x^T g_i(theta + s_x * beta*)
      - 1D EL testing E[g_tilde_i] = 0

    Compare to IFEL which freezes scores at theta_hat.
    """
    theta_hat_t = theta_hat if isinstance(theta_hat, torch.Tensor) \
        else torch.as_tensor(theta_hat, dtype=torch.double)
    x_star_t = torch.as_tensor(x_star, dtype=torch.double)
    n = X.shape[0]

    ifel_kw = _ifel_kw(variant, ridge, adjoint_solver, trunc_tau)

    # IFEL
    ifel = compute_ifel_pseudovalues(
        theta_hat_t, X, y, x_star_t, sigma,
        d_in, h1, h2, activation=activation, center=center,
        **ifel_kw)
    s_x = ifel["s_x"]
    v = ifel["v"]
    psi_hat = ifel["psi_hat"]
    r_x = ifel["r_x"]

    s_x_np = s_x.detach().cpu().numpy()
    theta_hat_np = theta_hat_t.detach().cpu().numpy()
    slope = float(r_x @ s_x)

    # IFEL CI
    ci_out = ifel_ci(theta_hat_t, X, y, x_star_t, sigma,
                     d_in, h1, h2, alpha=alpha,
                     activation=activation, center=center,
                     **ifel_kw)
    ci_lo, ci_hi = ci_out["ci"]

    # Grid — use sqrt(n)-scaled fallback
    if np.isfinite(ci_lo) and np.isfinite(ci_hi):
        half = ci_halfwidths * max(ci_hi - psi_hat, psi_hat - ci_lo)
    else:
        half = ci_halfwidths * 3.0 * float(v.std()) / np.sqrt(n)
    n_side = n_grid // 2
    psi_grid = np.concatenate([
        np.linspace(psi_hat - half, psi_hat, n_side + 1)[:-1],
        [psi_hat],
        np.linspace(psi_hat, psi_hat + half, n_side + 1)[1:],
    ])
    n_grid = len(psi_grid)
    center_idx = n_side
    cutoff = chi2.ppf(1.0 - alpha, df=1)

    if verbose:
        print(f"variant={variant}, center={center}, "
              f"solver={adjoint_solver}")
        print(f"||s_x|| = {np.linalg.norm(s_x_np):.4f}, "
              f"dh/dbeta = {slope:.4f}")
        print(f"psi_hat = {psi_hat:.6f}")
        print(f"IFEL CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
        print(f"Grid: {n_grid} pts, [{psi_grid[0]:.4f}, {psi_grid[-1]:.4f}]")

    # Center point
    G = _score_matrix(theta_hat_t, X, y, sigma, d_in, h1, h2, activation)
    g_proj_center = (G @ s_x).detach()
    el0 = el_ratio_mean_1d(g_proj_center, 0.0, mode="el")

    proj_stats = np.full(n_grid, np.inf)
    betas = np.full(n_grid, np.nan)
    proj_stats[center_idx] = el0["stat"] if el0["success"] else np.inf
    betas[center_idx] = 0.0

    if verbose:
        print(f"Center: Lambda_sub(psi_hat) = {proj_stats[center_idx]:.6f}")

    # Sweep with continuation
    def _sweep(index_range):
        prev_beta = 0.0
        for i in index_range:
            psi = psi_grid[i]
            beta = _find_beta(psi, theta_hat_np, s_x_np, x_star_t,
                              d_in, h1, h2, activation,
                              slope=slope, beta_prev=prev_beta)
            if beta is None:
                betas[i] = np.nan
                continue
            betas[i] = beta
            theta_np = theta_hat_np + s_x_np * beta
            theta_t = torch.as_tensor(theta_np, dtype=torch.double)
            Gi = _score_matrix(theta_t, X, y, sigma, d_in, h1, h2,
                               activation)
            g_proj = (Gi @ s_x).detach()
            el_res = el_ratio_mean_1d(g_proj, 0.0, mode="el")
            proj_stats[i] = el_res["stat"] if el_res["success"] else np.inf
            prev_beta = beta

    _sweep(range(center_idx + 1, n_grid))   # right
    _sweep(range(center_idx - 1, -1, -1))   # left

    # IFEL curve
    ifel_stats = np.empty(n_grid)
    for i, psi in enumerate(psi_grid):
        el_res = el_ratio_mean_1d(v, psi, mode="el")
        ifel_stats[i] = el_res["stat"] if el_res["success"] else np.inf

    # CI via bisection on interpolated submodel curve
    from scipy.interpolate import interp1d
    fm = np.isfinite(proj_stats)
    if fm.sum() >= 4:
        interp_fn = interp1d(psi_grid[fm], proj_stats[fm], kind="linear",
                             bounds_error=False, fill_value=np.inf)
        proj_ci = _invert_stat_curve(
            lambda p: float(interp_fn(p)),
            psi_hat,
            float(psi_grid[fm].min()), float(psi_grid[fm].max()),
            cutoff)
    else:
        proj_ci = (np.nan, np.nan)

    # Diagnostics — local = within IFEL CI or within c/sqrt(n)
    both = np.isfinite(proj_stats) & np.isfinite(ifel_stats)
    full_diffs = np.full(n_grid, np.nan)
    full_diffs[both] = np.abs(proj_stats[both] - ifel_stats[both])
    max_diff = float(np.nanmax(full_diffs)) if both.any() else np.nan

    # Local region: |psi - psi_hat| <= IFEL CI half-width (theory-aligned)
    if np.isfinite(ci_lo) and np.isfinite(ci_hi):
        local_half = max(ci_hi - psi_hat, psi_hat - ci_lo)
    else:
        local_half = float(v.std()) / np.sqrt(n)
    local_mask = both & (np.abs(psi_grid - psi_hat) <= local_half)
    local_sup = float(full_diffs[local_mask].max()) \
        if local_mask.any() else np.nan

    n_solved = int(np.isfinite(proj_stats).sum())

    if verbose:
        print(f"\nSolved {n_solved}/{n_grid} grid points")
        if np.isfinite(proj_ci[0]):
            print(f"Adjoint-line CI: [{proj_ci[0]:.4f}, {proj_ci[1]:.4f}]")
        else:
            print(f"Adjoint-line CI: not available")
        print(f"IFEL CI:         [{ci_lo:.4f}, {ci_hi:.4f}]")
        print(f"Local sup|diff| (within IFEL CI): {local_sup:.6f}")
        print(f"Global sup|diff|:                 {max_diff:.6f}")

    result = {
        "psi_grid": psi_grid, "psi_hat": psi_hat,
        "proj_stats": proj_stats, "ifel_stats": ifel_stats,
        "betas": betas, "cutoff": cutoff,
        "proj_ci": proj_ci, "ifel_ci": (ci_lo, ci_hi),
        "local_sup": local_sup, "global_sup": max_diff,
        "variant": variant, "center": center,
    }

    if plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        mask = np.isfinite(proj_stats)

        ax1.plot(psi_grid[mask], proj_stats[mask], "b-o", ms=4, lw=2,
                 label="Adjoint-line EL (exact)", zorder=5)
        ax1.plot(psi_grid, ifel_stats, "r--s", ms=3, lw=1.5,
                 label="IFEL (linearized)")
        ax1.axhline(cutoff, color="gray", ls=":", lw=1.5,
                     label=f"chi2(1) = {cutoff:.2f}")
        ax1.axvline(psi_hat, color="green", ls="--", lw=0.8, alpha=0.5)
        ax1.plot(psi_hat, 0.0, "ko", ms=8, zorder=5)
        if np.isfinite(proj_ci[0]):
            ax1.axvspan(proj_ci[0], proj_ci[1], alpha=0.08, color="blue",
                        label="Adjoint-line CI")
        if np.isfinite(ci_lo):
            ax1.axvspan(ci_lo, ci_hi, alpha=0.08, color="red",
                        label="IFEL CI")
        ax1.set_xlabel("psi")
        ax1.set_ylabel("EL statistic")
        ax1.set_title(f"Layer 2: Adjoint-line EL vs IFEL\n"
                      f"(variant={variant}, center={center})")
        ax1.legend(fontsize=7, loc="upper left")
        y_max = cutoff * 6
        if mask.any():
            y_max = min(y_max, float(np.nanmax(proj_stats[mask])) * 1.1)
        ax1.set_ylim(-0.2, max(y_max, 25))

        if both.any():
            ax2.plot(psi_grid[both], proj_stats[both] - ifel_stats[both],
                     "k-o", ms=3, lw=1.5)
            ax2.axhline(0, color="gray", ls="--", lw=0.8)
            ax2.axvline(psi_hat, color="green", ls="--", lw=0.8, alpha=0.5)
        ax2.set_xlabel("psi")
        ax2.set_ylabel("Lambda_line - Lambda_IFEL")
        ax2.set_title(f"Difference  (local sup = {local_sup:.4f})")

        plt.tight_layout()
        plt.savefig("adjoint_line_vs_ifel.png", dpi=150)
        plt.show()

    return result


# ── Approximate-root validation (Fix 6) ──────────────────────────────

def approx_root_test(theta_best, theta_quick, X, y, sigma, x_star,
                     d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                     variant="score", ridge=1e-10,
                     adjoint_solver="ridge", trunc_tau=1e-8,
                     n_samples=30, seed=42, verbose=True):
    """Compare centered vs uncentered IFEL on best-fit vs quick-fit theta_hat.

    Theory predicts:
      - Worse score root + centered: biased (first-order intercept error)
      - Worse score root + uncentered: corrects the bias
      - Well-optimized: both should agree
    """
    x_star_t = torch.as_tensor(x_star, dtype=torch.double)
    n = X.shape[0]
    ifel_kw = _ifel_kw(variant, ridge, adjoint_solver, trunc_tau)

    results = {}
    for label, theta in [("best", theta_best), ("quick", theta_quick)]:
        theta_t = theta if isinstance(theta, torch.Tensor) \
            else torch.as_tensor(theta, dtype=torch.double)

        G = _score_matrix(theta_t, X, y, sigma, d_in, h1, h2, activation)
        gbar_norm = float(G.mean(dim=0).norm())

        for cent in [False, True]:
            tag = f"{label}_{'cent' if cent else 'uncent'}"
            ifel = compute_ifel_pseudovalues(
                theta_t, X, y, x_star_t, sigma,
                d_in, h1, h2, activation=activation, center=cent,
                **ifel_kw)
            v = ifel["v"].detach().cpu().numpy()
            phi_bar = ifel["phi_bar"]

            rng = np.random.RandomState(seed)
            errs = []
            for _ in range(n_samples):
                weights = rng.dirichlet(np.ones(n) * float(n))
                psi_lin = float(np.dot(weights, v))
                theta_refit = _weighted_mle(
                    theta_t, weights, X, y, sigma,
                    d_in, h1, h2, activation)
                psi_act = float(net_output(
                    theta_refit, x_star_t, d_in, h1, h2, activation))
                errs.append(psi_act - psi_lin)
            errs = np.array(errs)
            results[tag] = {
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
                "mean_err": float(np.mean(errs)),
                "gbar_norm": gbar_norm,
                "phi_bar": phi_bar,
            }

    if verbose:
        print("--- Approximate-root validation ---")
        print(f"  {'config':<25s} {'||g_bar||':>10s} {'phi_bar':>10s} "
              f"{'RMSE':>10s} {'mean_err':>10s}")
        for tag in ["quick_uncent", "quick_cent",
                     "best_uncent", "best_cent"]:
            r = results[tag]
            print(f"  {tag:<25s} {r['gbar_norm']:10.2e} {r['phi_bar']:10.2e} "
                  f"{r['rmse']:10.6f} {r['mean_err']:10.6f}")
        print()
        print("  Expected: quick+centered has larger |mean_err| than "
              "quick+uncentered.")
        print("  Expected: best-fit values should be similar for both.")

    return results


# ── Layer 3: Coverage (delegates to simulation.py) ───────────────────

def coverage_test(variant="score", ridge=1e-10,
                  adjoint_solver="ridge", trunc_tau=1e-8,
                  n_grid=(120,), M=300, sigma=0.40,
                  d_in=1, h1=2, h2=2,
                  activation=DEFAULT_ACTIVATION,
                  base_seed=0, n_jobs=16):
    """Layer 3: delegates to phase2_wilks_calibration_and_coverage.

    Runs in a subprocess to avoid fork-after-autograd conflict
    (PyTorch autograd thread-local state is unsafe across fork).
    """
    import subprocess, sys, json, textwrap
    script = textwrap.dedent(f"""\
        import json, numpy as np
        from simulation import phase2_wilks_calibration_and_coverage
        results = phase2_wilks_calibration_and_coverage(
            n_grid={n_grid}, M_grid=({M},),
            base_seed={base_seed}, d_in={d_in}, h1={h1}, h2={h2},
            sigma={sigma}, ridge={ridge}, n_jobs={n_jobs},
            activation="{activation}",
            variant="{variant}", adjoint_solver="{adjoint_solver}",
            trunc_tau={trunc_tau})
        # Emit JSON on a tagged line for parsing
        class NpEnc(json.JSONEncoder):
            def default(self, o):
                if isinstance(o, (np.integer,)): return int(o)
                if isinstance(o, (np.floating,)): return float(o)
                if isinstance(o, np.ndarray): return o.tolist()
                if isinstance(o, (np.bool_,)): return bool(o)
                return super().default(o)
        print("__RESULTS_JSON__" + json.dumps(results, cls=NpEnc))
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=1800)

    # Print phase2 output (progress bars, summary tables)
    for line in (result.stdout or "").splitlines():
        if not line.startswith("__RESULTS_JSON__"):
            print(line)
    if result.stderr:
        # tqdm writes to stderr
        for line in result.stderr.splitlines():
            if "Traceback" in line or "Error" in line:
                print(f"  [stderr] {line}")

    if result.returncode != 0:
        print(f"  Coverage subprocess exited with code {result.returncode}")
        if result.stderr:
            # Print last 20 lines of stderr for debugging
            for line in result.stderr.splitlines()[-20:]:
                print(f"  [stderr] {line}")
        return {"success": False, "returncode": result.returncode}

    # Parse structured results
    for line in (result.stdout or "").splitlines():
        if line.startswith("__RESULTS_JSON__"):
            parsed = json.loads(line[len("__RESULTS_JSON__"):])
            return {"success": True, "results": parsed}

    return {"success": True, "results": []}


# ── Run all validation layers ─────────────────────────────────────────

def run_validation(seed=123, n=120, sigma=0.40, variant="score",
                   ridge=1e-10, adjoint_solver="ridge", trunc_tau=1e-8,
                   center=False, verbose=True,
                   coverage_M=200):
    """Run Layers 0-3 + approximate-root test."""
    print("Setting up data...")
    cfg, theta_hat, X, y, x_star = _setup_data(seed, n, sigma)
    ifel_kw = _ifel_kw(variant, ridge, adjoint_solver, trunc_tau)

    print("\n" + "=" * 60)
    print("LAYER 0: Sanity checks")
    print("=" * 60)
    l0 = layer0_checks(theta_hat, X, y, sigma, x_star,
                       cfg.d_in, cfg.h1, cfg.h2,
                       activation=cfg.activation,
                       center=center, **ifel_kw)

    print("\n" + "=" * 60)
    print("LAYER 1: Local weighted-refit benchmark")
    print("=" * 60)
    refit_res = local_refit_test(
        theta_hat, X, y, sigma, x_star,
        cfg.d_in, cfg.h1, cfg.h2,
        activation=cfg.activation,
        center=center, n_samples=50, seed=seed,
        verbose=verbose, **ifel_kw)

    print("\n" + "=" * 60)
    print("LAYER 2: Adjoint-line EL")
    print("=" * 60)
    line_res = adjoint_line_el(
        theta_hat, X, y, sigma, x_star,
        cfg.d_in, cfg.h1, cfg.h2,
        activation=cfg.activation,
        center=center, n_grid=51, verbose=verbose,
        **ifel_kw)

    print("\n" + "=" * 60)
    print("APPROXIMATE-ROOT VALIDATION")
    print("=" * 60)
    # Quick fit (1 restart) as "less polished" baseline
    theta_quick = fit_student(X, y, sigma, cfg.d_in, cfg.h1, cfg.h2,
                              seed=seed, n_restarts=1,
                              activation=cfg.activation)
    ar_res = approx_root_test(
        theta_hat, theta_quick, X, y, sigma, x_star,
        cfg.d_in, cfg.h1, cfg.h2,
        activation=cfg.activation,
        n_samples=30, seed=seed, verbose=verbose,
        **ifel_kw)

    print("\n" + "=" * 60)
    print("LAYER 3: Coverage (parallelized)")
    print("=" * 60)
    cov_res = coverage_test(
        variant=variant, ridge=ridge,
        adjoint_solver=adjoint_solver, trunc_tau=trunc_tau,
        n_grid=(n,), M=coverage_M, sigma=sigma,
        d_in=cfg.d_in, h1=cfg.h1, h2=cfg.h2,
        activation=cfg.activation)

    # ── Summary table ──
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Config: variant={variant}, solver={adjoint_solver}, "
          f"center={center}, n={n}, sigma={sigma}")
    print()
    print(f"{'Layer':<30s} {'Metric':<30s} {'Value':>12s}")
    print("-" * 72)
    # Layer 0
    print(f"{'L0: Sanity':<30s} {'||g_bar||':<30s} "
          f"{l0['gbar_norm']:12.2e}")
    print(f"{'':<30s} {'||A s_x - r_x||/||r_x||':<30s} "
          f"{l0['adjoint_resid']:12.2e}")
    print(f"{'':<30s} {'Lambda_IFEL(center)':<30s} "
          f"{l0['ifel_stat_center']:12.6f}")
    # Layer 1
    for alpha_d in [k for k in refit_res if isinstance(k, float)]:
        r = refit_res[alpha_d]
        print(f"{'L1: Refit a=' + str(int(alpha_d)):<30s} "
              f"{'RMSE':<30s} {r['rmse']:12.6f}")
        print(f"{'':<30s} {'correlation':<30s} "
              f"{r['correlation']:12.6f}")
        print(f"{'':<30s} {'median ||w-score||':<30s} "
              f"{r['median_score_resid']:12.2e}")
    if "scaling" in refit_res and "slope" in refit_res["scaling"]:
        print(f"{'L1: Scaling':<30s} {'log-log slope':<30s} "
              f"{refit_res['scaling']['slope']:12.2f}")
    # Layer 2
    print(f"{'L2: Adjoint-line':<30s} {'solved pts':<30s} "
          f"{int(np.isfinite(line_res['proj_stats']).sum()):>5d}"
          f"/{len(line_res['proj_stats']):d}       ")
    print(f"{'':<30s} {'local sup|diff|':<30s} "
          f"{line_res['local_sup']:12.6f}")
    print(f"{'':<30s} {'IFEL CI':<30s} "
          f"[{line_res['ifel_ci'][0]:.4f}, {line_res['ifel_ci'][1]:.4f}]")
    if np.isfinite(line_res['proj_ci'][0]):
        print(f"{'':<30s} {'Adjoint-line CI':<30s} "
              f"[{line_res['proj_ci'][0]:.4f}, {line_res['proj_ci'][1]:.4f}]")
    # Approx root
    print(f"{'Approx-root':<30s} {'quick uncent RMSE':<30s} "
          f"{ar_res['quick_uncent']['rmse']:12.6f}")
    print(f"{'':<30s} {'quick cent RMSE':<30s} "
          f"{ar_res['quick_cent']['rmse']:12.6f}")
    print(f"{'':<30s} {'best uncent RMSE':<30s} "
          f"{ar_res['best_uncent']['rmse']:12.6f}")
    print(f"{'':<30s} {'best cent RMSE':<30s} "
          f"{ar_res['best_cent']['rmse']:12.6f}")
    # Coverage
    if isinstance(cov_res, dict) and cov_res.get("success") and cov_res.get("results"):
        for cfg_r in cov_res["results"]:
            rn = cfg_r["n"]
            rM = cfg_r["M"]
            for alpha_str, cov_data in cfg_r.get("coverage", {}).items():
                for x_str, xd in cov_data.items():
                    print(f"{'L3: n='+str(rn)+' a='+alpha_str+' x='+x_str:<30s} "
                          f"{'coverage':<30s} {xd['coverage']:12.3f}")
            cal = cfg_r.get("calibration", {})
            for x_str, ks_val in cal.get("ks_by_x", {}).items():
                cvm_val = cal.get("cvm_by_x", {}).get(x_str, float("nan"))
                print(f"{'L3: Wilks x='+x_str:<30s} "
                      f"{'KS / CvM':<30s} "
                      f"{ks_val:.4f} / {cvm_val:.4f}")
    else:
        print(f"{'L3: Coverage':<30s} {'FAILED or no results':<30s}")

    return {"layer0": l0, "refit": refit_res, "line": line_res,
            "approx_root": ar_res, "coverage": cov_res}


if __name__ == "__main__":
    run_validation()

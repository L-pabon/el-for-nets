"""Numerical profile EL

Computes Λ_prof(ψ) = min_{θ: h(θ)=ψ} Λ_EL(θ) by solving the nested
optimization exactly — no linearization, no pseudo-values.

Supports both EL and AEL variants (multivariate), reparameterized profiling
via output bias elimination, and permutation-symmetry-aware restarts.

Includes five validation experiments (A-E) and a benchmark ladder.

Usage:
  python numerical_el.py                  # default benchmark
  python numerical_el.py exp_a            # Experiment A: 4-curve comparison
  python numerical_el.py exp_b            # Experiment B: feasibility map
  python numerical_el.py exp_c            # Experiment C: branch sensitivity
  python numerical_el.py exp_d            # Experiment D: increasing-n
  python numerical_el.py exp_e [M] [jobs] # Experiment E: coverage study
  python numerical_el.py ladder           # Benchmark ladder
"""
import sys
import math
import itertools
import multiprocessing as mp
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output, negloglik_i,
    _score_matrix, _apply_activation, unpack_theta, pack_theta,
    compute_ifel_pseudovalues, el_ratio_mean_1d,
    _el_ratio_mean_1d_with_fallback, ifel_ci_from_values,
)

try:
    from torch.func import vmap, grad as func_grad
    HAS_TORCH_FUNC = True
except ImportError:
    HAS_TORCH_FUNC = False
from optimizers import fit_teacher, fit_student
from simulation import generate_data, axis_point

torch.set_default_dtype(torch.double)


# ── Section 1: Multivariate EL dual solver ────────────────────────────

def multivariate_el_dual(G, max_iter=200, tol=1e-8):
    """Solve the p-dim EL dual: max_λ Σ log(1 + λᵀ g_i).

    Pass augmented G for AEL (caller handles augmentation).
    Returns (lam, stat, success).
    """
    G = np.asarray(G, dtype=np.float64)
    n, p = G.shape
    lam = np.zeros(p)
    prev_obj = 0.0

    for it in range(max_iter):
        d = 1.0 + G @ lam
        if np.any(d <= 0):
            return lam, np.inf, False

        w = 1.0 / d
        grad = G.T @ w
        grad_norm = np.linalg.norm(grad)
        obj = np.sum(np.log(d))

        if grad_norm < tol or (it > 0 and abs(obj - prev_obj) < 1e-14):
            stat = 2.0 * obj
            return lam, stat, True
        prev_obj = obj

        w2 = w ** 2
        H_neg = (G * w2[:, None]).T @ G

        evals, evecs = np.linalg.eigh(H_neg)
        threshold = max(1e-10 * evals.max(), 1e-30)
        with np.errstate(divide='ignore', over='ignore'):
            evals_inv = np.where(evals > threshold, 1.0 / evals, 0.0)
        delta = evecs @ (evals_inv * (evecs.T @ grad))

        Gd = G @ delta
        step = 1.0
        neg_mask = Gd < -1e-15
        if np.any(neg_mask):
            max_step = np.min(-d[neg_mask] / Gd[neg_mask])
            step = min(step, 0.99 * max_step)

        obj = np.sum(np.log(d))
        slope = grad @ delta
        for _ in range(40):
            lam_new = lam + step * delta
            d_trial = 1.0 + G @ lam_new
            if np.all(d_trial > 0):
                obj_new = np.sum(np.log(d_trial))
                if obj_new >= obj + 1e-4 * step * slope:
                    break
            step *= 0.5
        else:
            stat = 2.0 * np.sum(np.log(d))
            return lam, stat, grad_norm < tol * 100

        lam = lam_new

    d = 1.0 + G @ lam
    if np.any(d <= 0):
        return lam, np.inf, False
    stat = 2.0 * np.sum(np.log(d))
    grad = G.T @ (1.0 / d)
    ok = np.linalg.norm(grad) < tol * 100 or abs(obj - prev_obj) < 1e-12
    return lam, stat, ok


# ── Section 2: AEL augmentation + EL stat/gradient ───────────────────

def _augment_scores(G_np, el_mode):
    """Augment score matrix for AEL. Returns (G_work, a_n)."""
    if el_mode != "ael":
        return G_np, None
    n = G_np.shape[0]
    g_bar = G_np.mean(axis=0)
    a_n = max(1.0, 0.5 * np.log(max(n, 2)))
    G_aug = np.vstack([G_np, -a_n * g_bar.reshape(1, -1)])
    return G_aug, a_n


def _el_stat_and_grad(theta_np, X, y, sigma, d_in, h1, h2,
                       activation=DEFAULT_ACTIVATION, el_mode="el"):
    """Compute Λ_EL(θ) and ∇_θ Λ_EL via the envelope theorem.

    For AEL: augments the score matrix and adds the gradient correction
    for the synthetic observation g_{n+1} = -a_n * ḡ.
    """
    p = len(theta_np)
    n = X.shape[0]
    theta = torch.tensor(theta_np, dtype=torch.float64)

    G = _score_matrix(theta, X, y, sigma, d_in, h1, h2, activation)
    G_np = G.numpy()

    G_work, a_n = _augment_scores(G_np, el_mode)
    lam_np, stat, success = multivariate_el_dual(G_work)
    if not success:
        return 1e10, np.zeros(p), False

    d = 1.0 + G_work @ lam_np
    lam_torch = torch.tensor(lam_np, dtype=torch.float64)

    if HAS_TORCH_FUNC:
        def li(th, xi, yi):
            return negloglik_i(th, xi, yi, sigma, d_in, h1, h2, activation)

        def gi_dot_lam(th, xi, yi):
            return func_grad(li)(th, xi, yi) @ lam_torch

        hvps = vmap(func_grad(gi_dot_lam), in_dims=(None, 0, 0))(
            theta, X, y)                                    # (n, p)
        d_obs = torch.tensor(d[:n], dtype=torch.float64)
        grad = (2.0 * hvps / d_obs[:, None]).sum(dim=0)
        if a_n is not None:
            hvp_sum = hvps.sum(dim=0)
            grad = grad + (2.0 * (-a_n / n) / d[n]) * hvp_sum
        grad = grad.numpy()
    else:
        grad = np.zeros(p)
        hvp_sum = np.zeros(p)
        for i in range(n):
            th = theta.clone().requires_grad_(True)
            loss_i = negloglik_i(th, X[i], y[i], sigma, d_in, h1, h2,
                                 activation)
            gi = torch.autograd.grad(loss_i, th, create_graph=True)[0]
            hvp = torch.autograd.grad(gi @ lam_torch, th)[0].detach().numpy()
            grad += 2.0 * hvp / d[i]
            hvp_sum += hvp
        if a_n is not None:
            grad += 2.0 * (-a_n / n) * hvp_sum / d[n]

    return stat, grad, True


def _el_stat_only(theta_np, X, y, sigma, d_in, h1, h2,
                   activation=DEFAULT_ACTIVATION, el_mode="el"):
    """Compute Λ_EL(θ) without gradient (faster)."""
    theta = torch.tensor(theta_np, dtype=torch.float64)
    G = _score_matrix(theta, X, y, sigma, d_in, h1, h2, activation)
    G_work, _ = _augment_scores(G.numpy(), el_mode)
    _, stat, success = multivariate_el_dual(G_work)
    return stat if success else np.inf


# ── Section 3: Profile EL at single ψ (SLSQP) ───────────────────────

def profile_el_at_psi(psi, theta_hat_np, X, y, sigma, x_star,
                       d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                       el_mode="el", n_restarts=5, theta_init=None, seed=0):
    """Solve min_{θ: h(θ)=ψ} Λ_EL(θ) via SLSQP with analytical gradients."""
    p = theta_hat_np.shape[0]

    _cache = {}

    def _get_stat_grad(theta_np):
        key = theta_np.tobytes()
        if key not in _cache:
            _cache[key] = _el_stat_and_grad(
                theta_np, X, y, sigma, d_in, h1, h2, activation,
                el_mode=el_mode)
        return _cache[key]

    def objective(theta_np):
        stat, _, _ = _get_stat_grad(theta_np)
        return stat

    def objective_jac(theta_np):
        _, grad, _ = _get_stat_grad(theta_np)
        return grad

    def constraint_fn(theta_np):
        theta = torch.as_tensor(theta_np, dtype=torch.float64)
        return float(net_output(theta, x_star, d_in, h1, h2, activation)) - psi

    def constraint_jac(theta_np):
        theta = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)
        val = net_output(theta, x_star, d_in, h1, h2, activation)
        return torch.autograd.grad(val, theta)[0].detach().numpy()

    constraint = {'type': 'eq', 'fun': constraint_fn, 'jac': constraint_jac}

    starts = []
    if theta_init is not None:
        starts.append(theta_init.copy())
    starts.append(theta_hat_np.copy())

    rng = np.random.RandomState(seed)
    grad_h = constraint_jac(theta_hat_np)
    gh_norm_sq = grad_h @ grad_h
    if gh_norm_sq > 1e-24:
        for _ in range(max(0, n_restarts - len(starts))):
            pert = 0.1 * rng.randn(p)
            pert -= (pert @ grad_h / gh_norm_sq) * grad_h
            start = theta_hat_np + pert
            residual = constraint_fn(start)
            start -= residual / gh_norm_sq * grad_h
            starts.append(start)

    best_stat, best_theta, best_success = np.inf, theta_hat_np.copy(), False

    for x0 in starts:
        _cache.clear()
        try:
            result = minimize(
                objective, x0, jac=objective_jac, method='SLSQP',
                constraints=constraint,
                options={'maxiter': 300, 'ftol': 1e-12})
            constr_viol = abs(constraint_fn(result.x))
            if constr_viol < 1e-4 and result.fun < best_stat:
                best_stat = result.fun
                best_theta = result.x.copy()
                best_success = True
        except Exception:
            pass

    return best_stat, best_theta, best_success


# ── Section 4: Reparameterization via output bias (Phase 3) ──────────

def _theta_with_b3(theta_12_np, psi, x_star, d_in, h1, h2, activation):
    """Reconstruct full θ from nuisance params by computing b3 = ψ - W3@z2."""
    theta_12 = torch.tensor(theta_12_np, dtype=torch.float64)
    x_t = torch.as_tensor(x_star, dtype=torch.float64)

    idx = 0
    W1 = theta_12[idx:idx + h1 * d_in].reshape(h1, d_in); idx += h1 * d_in
    b1 = theta_12[idx:idx + h1]; idx += h1
    W2 = theta_12[idx:idx + h2 * h1].reshape(h2, h1); idx += h2 * h1
    b2 = theta_12[idx:idx + h2]; idx += h2
    W3 = theta_12[idx:idx + h2].reshape(1, h2)

    z1 = _apply_activation(W1 @ x_t + b1, activation)
    z2 = _apply_activation(W2 @ z1 + b2, activation)
    b3_val = float(psi) - float((W3 @ z2).squeeze())

    return np.concatenate([theta_12_np, [b3_val]])


def _b3_jacobian(theta_12_np, x_star, d_in, h1, h2, activation):
    """Compute ∂b3/∂θ_{1:p-1} where b3 = ψ - W3@z2."""
    theta_12 = torch.tensor(theta_12_np, dtype=torch.float64, requires_grad=True)
    x_t = torch.as_tensor(x_star, dtype=torch.float64)

    idx = 0
    W1 = theta_12[idx:idx + h1 * d_in].reshape(h1, d_in); idx += h1 * d_in
    b1 = theta_12[idx:idx + h1]; idx += h1
    W2 = theta_12[idx:idx + h2 * h1].reshape(h2, h1); idx += h2 * h1
    b2 = theta_12[idx:idx + h2]; idx += h2
    W3 = theta_12[idx:idx + h2].reshape(1, h2)

    z1 = _apply_activation(W1 @ x_t + b1, activation)
    z2 = _apply_activation(W2 @ z1 + b2, activation)
    h_val = (W3 @ z2).squeeze()

    grad = torch.autograd.grad(h_val, theta_12)[0]
    return -grad.detach().numpy()


def profile_el_at_psi_reparam(psi, theta_hat_np, X, y, sigma, x_star,
                               d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                               el_mode="el", n_restarts=5, theta_init=None,
                               seed=0, use_symmetry_starts=False):
    """Solve min_{θ: h(θ)=ψ} Λ_EL(θ) via reparameterized L-BFGS-B.

    Eliminates b3 analytically: b3 = ψ - W3@z2, optimizes over θ_{1:p-1}.
    """
    p = len(theta_hat_np)
    p_red = p - 1

    def obj_and_grad(theta_12_np):
        theta_full = _theta_with_b3(theta_12_np, psi, x_star, d_in, h1, h2,
                                     activation)
        stat, grad_full, success = _el_stat_and_grad(
            theta_full, X, y, sigma, d_in, h1, h2, activation,
            el_mode=el_mode)
        if not success:
            return 1e10, np.zeros(p_red)
        db3 = _b3_jacobian(theta_12_np, x_star, d_in, h1, h2, activation)
        grad_12 = grad_full[:p_red] + grad_full[-1] * db3
        return stat, grad_12

    # Build starting points
    starts = []
    if theta_init is not None:
        starts.append(theta_init[:p_red].copy())
    starts.append(theta_hat_np[:p_red].copy())

    if use_symmetry_starts:
        for perm_theta in _generate_permuted_thetas(theta_hat_np, d_in, h1, h2):
            starts.append(perm_theta[:p_red].copy())

    rng = np.random.RandomState(seed)
    while len(starts) < n_restarts:
        starts.append(theta_hat_np[:p_red] + 0.1 * rng.randn(p_red))

    best_stat, best_theta = np.inf, theta_hat_np.copy()
    best_success = False

    for x0 in starts:
        try:
            result = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B',
                              options={'maxiter': 300, 'ftol': 1e-12})
            theta_full = _theta_with_b3(result.x, psi, x_star, d_in, h1, h2,
                                         activation)
            stat = _el_stat_only(theta_full, X, y, sigma, d_in, h1, h2,
                                  activation, el_mode=el_mode)
            if stat < best_stat:
                best_stat = stat
                best_theta = theta_full
                best_success = True
        except Exception:
            pass

    return best_stat, best_theta, best_success


# ── Section 5: Permutation symmetry (Phase 4) ────────────────────────

def _generate_permuted_thetas(theta_np, d_in, h1, h2):
    """Generate all S_{h1} × S_{h2} permutation-equivalent θ vectors."""
    theta = torch.tensor(theta_np, dtype=torch.float64)
    W1, b1, W2, b2, W3, b3 = unpack_theta(theta, d_in, h1, h2)

    results = []
    for perm1 in itertools.permutations(range(h1)):
        for perm2 in itertools.permutations(range(h2)):
            p1 = list(perm1)
            p2 = list(perm2)
            W1_new = W1[p1]
            b1_new = b1[p1]
            W2_new = W2[p2][:, p1]
            b2_new = b2[p2]
            W3_new = W3[:, p2]
            theta_new = pack_theta(W1_new, b1_new, W2_new, b2_new,
                                    W3_new, b3)
            results.append(theta_new.numpy())

    return results


def _canonicalize_theta(theta_np, d_in, h1, h2):
    """Sort hidden units to canonical order (|W3| descending, then col norms)."""
    theta = torch.tensor(theta_np, dtype=torch.float64)
    W1, b1, W2, b2, W3, b3 = unpack_theta(theta, d_in, h1, h2)

    # Layer 2: sort by |W3[0,j]| descending
    order2 = torch.argsort(W3[0].abs(), descending=True).tolist()
    W2 = W2[order2]
    b2 = b2[order2]
    W3 = W3[:, order2]

    # Layer 1: sort by W2 column norms descending
    col_norms = W2.norm(dim=0)
    order1 = torch.argsort(col_norms, descending=True).tolist()
    W1 = W1[order1]
    b1 = b1[order1]
    W2 = W2[:, order1]

    return pack_theta(W1, b1, W2, b2, W3, b3).numpy()


# ── Section 6: Full profile EL curve (Phases 1+2+3+4) ────────────────

def profile_el_curve(theta_hat, X, y, sigma, x_star,
                      d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                      psi_grid=None, n_grid=41, t_range=(-4, 4),
                      el_mode="el", use_reparam=True,
                      use_symmetry_starts=True,
                      n_restarts=5, seed=42, verbose=True):
    """Compute Λ_prof(ψ) over a local grid, sweeping outward from ψ̂."""
    theta_hat_np = theta_hat.detach().cpu().numpy()
    psi_hat = float(net_output(theta_hat, x_star, d_in, h1, h2, activation))

    if psi_grid is None:
        # Local grid from GOEL pseudovalues
        ifel = compute_ifel_pseudovalues(
            theta_hat, X, y, x_star, sigma, d_in, h1, h2,
            variant="score", ridge=1e-10, adjoint_solver="ridge")
        v = ifel["v"].detach().cpu().numpy()
        n = X.shape[0]
        se = np.std(v) / np.sqrt(n)
        t_lo, t_hi = t_range
        psi_grid = psi_hat + np.linspace(t_lo, t_hi, n_grid) * se
        # Force ψ̂ into grid exactly
        psi_grid = np.sort(np.unique(np.r_[psi_grid, psi_hat]))

    order = np.argsort(np.abs(psi_grid - psi_hat))

    stats = np.full(len(psi_grid), np.inf)
    theta_opts = np.full((len(psi_grid), theta_hat_np.shape[0]), np.nan)
    warm_start = None

    iterator = tqdm(order, desc="profile EL") if verbose else order
    for idx in iterator:
        psi = psi_grid[idx]
        if use_reparam:
            stat, theta_opt, success = profile_el_at_psi_reparam(
                psi, theta_hat_np, X, y, sigma, x_star,
                d_in, h1, h2, activation=activation,
                el_mode=el_mode, n_restarts=n_restarts,
                theta_init=warm_start, seed=seed + idx,
                use_symmetry_starts=use_symmetry_starts)
        else:
            stat, theta_opt, success = profile_el_at_psi(
                psi, theta_hat_np, X, y, sigma, x_star,
                d_in, h1, h2, activation=activation,
                el_mode=el_mode, n_restarts=n_restarts,
                theta_init=warm_start, seed=seed + idx)
        stats[idx] = stat
        theta_opts[idx] = theta_opt
        if success:
            warm_start = theta_opt
        if verbose and hasattr(iterator, 'set_postfix'):
            iterator.set_postfix(psi=f"{psi:.3f}", stat=f"{stat:.2f}")

    return {"psi_grid": psi_grid, "stats": stats,
            "theta_opts": theta_opts, "psi_hat": psi_hat}


# ── Section 7: GOEL curve ─────────────────────────────────────────────

def goel_curve(theta_hat, X, y, sigma, x_star,
                d_in, h1, h2, psi_grid, activation=DEFAULT_ACTIVATION,
                variant="score", ridge=1e-10, el_mode="el_then_ael"):
    """Compute GOEL Λ(ψ) using ifel_core. Returns (stats, v)."""
    ifel = compute_ifel_pseudovalues(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        variant=variant, ridge=ridge, adjoint_solver="ridge",
        activation=activation)
    v = ifel["v"].detach().cpu().numpy()

    stats = np.full(len(psi_grid), np.inf)
    for i, psi in enumerate(psi_grid):
        res = _el_ratio_mean_1d_with_fallback(v, psi, mode=el_mode)
        if res["success"]:
            stats[i] = res["stat"]
    return stats, v


# ── Section 8: Comparison + Plotting ──────────────────────────────────

def _grid_ci(stats, psi_grid, cutoff):
    """CI from grid inversion."""
    inside = np.isfinite(stats) & (stats <= cutoff)
    if not np.any(inside):
        return (np.nan, np.nan)
    return (float(psi_grid[inside].min()), float(psi_grid[inside].max()))


def compare_profile_vs_goel(theta_hat, X, y, sigma, x_star,
                              d_in, h1, h2, activation=DEFAULT_ACTIVATION,
                              n_grid=41, n_restarts=5, seed=42,
                              variant="score", ridge=1e-10,
                              el_mode="ael", alpha=0.05, plot=True):
    """Compute both curves and compare."""
    # Score balance diagnostic
    theta_hat_np = theta_hat.detach().cpu().numpy()
    G_diag = _score_matrix(theta_hat, X, y, sigma, d_in, h1, h2, activation)
    g_bar_norm = float(G_diag.mean(dim=0).norm())
    print(f"\n  ||g_bar(theta_hat)|| = {g_bar_norm:.2e}")

    prof = profile_el_curve(
        theta_hat, X, y, sigma, x_star, d_in, h1, h2,
        activation=activation, n_grid=n_grid, n_restarts=n_restarts,
        el_mode=el_mode, seed=seed)

    psi_grid = prof["psi_grid"]
    psi_hat = prof["psi_hat"]
    profile_stats = prof["stats"]

    goel_stats, v = goel_curve(
        theta_hat, X, y, sigma, x_star, d_in, h1, h2,
        psi_grid, activation=activation, variant=variant, ridge=ridge,
        el_mode="el_then_ael" if el_mode == "ael" else el_mode)

    cutoff = float(chi2.ppf(1.0 - alpha, df=1))

    prof_ci = _grid_ci(profile_stats, psi_grid, cutoff)
    goel_ci = _grid_ci(goel_stats, psi_grid, cutoff)

    idx_hat = np.argmin(np.abs(psi_grid - psi_hat))
    n_prof_finite = int(np.sum(np.isfinite(profile_stats)))
    n_goel_finite = int(np.sum(np.isfinite(goel_stats)))

    print(f"  psi_hat = {psi_hat:.4f}")
    print(f"  Profile stat at psi_hat: {profile_stats[idx_hat]:.4f}  (should be ~0)")
    print(f"  GOEL stat at psi_hat:    {goel_stats[idx_hat]:.4f}  (should be ~0)")
    print(f"  Finite grid points: profile={n_prof_finite}/{len(psi_grid)}, "
          f"GOEL={n_goel_finite}/{len(psi_grid)}")

    print(f"  Profile CI: [{prof_ci[0]:.4f}, {prof_ci[1]:.4f}]  "
          f"width = {prof_ci[1] - prof_ci[0]:.4f}")
    print(f"  GOEL CI:    [{goel_ci[0]:.4f}, {goel_ci[1]:.4f}]  "
          f"width = {goel_ci[1] - goel_ci[0]:.4f}")

    both_finite = np.isfinite(profile_stats) & np.isfinite(goel_stats)
    max_diff = np.nan
    if np.any(both_finite):
        max_diff = np.max(np.abs(
            profile_stats[both_finite] - goel_stats[both_finite]))
        print(f"  Max |profile - GOEL| = {max_diff:.4f}")

    if plot:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.plot(psi_grid, profile_stats, 'b-', lw=2,
                label=f"Profile {el_mode.upper()}")
        ax.plot(psi_grid, goel_stats, 'r--', lw=2,
                label="GOEL")
        ax.axhline(cutoff, color='k', ls=':', lw=1,
                    label=f"chi2(1, {alpha}) = {cutoff:.2f}")
        ax.axvline(psi_hat, color='gray', ls=':', lw=1, alpha=0.5)
        ax.set_xlabel("psi")
        ax.set_ylabel("EL ratio statistic")
        ax.set_title("Profile EL vs GOEL")
        ax.legend()
        ax.set_ylim(-0.5, max(cutoff * 3, 10))
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.savefig("profile_vs_goel.png", dpi=150, bbox_inches="tight")
        print("  Saved profile_vs_goel.png")

    return {"psi_grid": psi_grid, "profile_stats": profile_stats,
            "goel_stats": goel_stats, "psi_hat": psi_hat,
            "prof_ci": prof_ci, "goel_ci": goel_ci, "cutoff": cutoff,
            "max_diff": max_diff, "g_bar_norm": g_bar_norm}


def run_benchmark(seed=123, n=120, sigma=0.40, n_grid=41, el_mode="ael",
                  **kwargs):
    """End-to-end: generate data, fit model, run comparison."""
    d_in, h1, h2 = 1, 2, 2

    print("Fitting teacher...")
    theta_true = fit_teacher(d_in, h1, h2, seed=seed)
    X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                          n=n, sigma=sigma)
    print("Fitting student...")
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed,
                             n_restarts=3)

    x_star = axis_point(0.0, d_in=d_in)
    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))
    psi_hat = float(net_output(theta_hat, x_star, d_in, h1, h2))

    print(f"  n={n}, sigma={sigma}, p={n_params(d_in, h1, h2)}")
    print(f"  psi_true = {psi_true:.4f}, psi_hat = {psi_hat:.4f}")

    result = compare_profile_vs_goel(
        theta_hat, X, y, sigma, x_star, d_in, h1, h2,
        n_grid=n_grid, el_mode=el_mode, **kwargs)

    prof_covered = result["prof_ci"][0] <= psi_true <= result["prof_ci"][1]
    goel_covered = result["goel_ci"][0] <= psi_true <= result["goel_ci"][1]
    print(f"\n  psi_true covered by Profile: {prof_covered}")
    print(f"  psi_true covered by GOEL:    {goel_covered}")

    return result


# ── Section 9: Experiment setup helper ────────────────────────────────

def _random_teacher(d_in, h1, h2, seed=0):
    """Random teacher for models too small to approximate sin(x)."""
    gen = torch.Generator().manual_seed(seed)
    return 0.5 * torch.randn(n_params(d_in, h1, h2), generator=gen)


def _setup_experiment(seed=123, n=120, sigma=0.40, d_in=1, h1=2, h2=2,
                       n_grid=41, t_range=(-4, 4)):
    """Common setup: fit models, build local grid from GOEL pseudovalues."""
    print("Fitting teacher...")
    try:
        theta_true = fit_teacher(d_in, h1, h2, seed=seed)
    except RuntimeError:
        print("  (using random teacher)")
        theta_true = _random_teacher(d_in, h1, h2, seed=seed)
    X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                          n=n, sigma=sigma)
    print("Fitting student...")
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed,
                             n_restarts=3)
    x_star = axis_point(0.0, d_in=d_in)

    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))
    psi_hat = float(net_output(theta_hat, x_star, d_in, h1, h2))

    ifel = compute_ifel_pseudovalues(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        variant="score", ridge=1e-10, adjoint_solver="ridge")
    v = ifel["v"].detach().cpu().numpy()
    se = np.std(v) / np.sqrt(n)
    t_lo, t_hi = t_range
    psi_grid = psi_hat + np.linspace(t_lo, t_hi, n_grid) * se
    psi_grid = np.sort(np.unique(np.r_[psi_grid, psi_hat]))

    print(f"  n={n}, sigma={sigma}, p={n_params(d_in, h1, h2)}")
    print(f"  psi_true={psi_true:.4f}, psi_hat={psi_hat:.4f}, se={se:.4f}")

    return {
        "theta_true": theta_true, "theta_hat": theta_hat,
        "X": X, "y": y, "sigma": sigma, "x_star": x_star,
        "d_in": d_in, "h1": h1, "h2": h2,
        "psi_true": psi_true, "psi_hat": psi_hat,
        "psi_grid": psi_grid, "v": v, "se": se, "n": n,
    }


# ── Section 10: Experiments A-E ───────────────────────────────────────

def experiment_a_apples_to_apples(seed=123, n=120, sigma=0.40, n_grid=41,
                                    n_restarts=5):
    """Experiment A: compare 4 curves (profile-EL, profile-AEL, GOEL-EL, GOEL-AEL)."""
    print("\n=== Experiment A: Apples-to-Apples ===")
    s = _setup_experiment(seed=seed, n=n, sigma=sigma, n_grid=n_grid)
    psi_grid = s["psi_grid"]
    cutoff = float(chi2.ppf(0.95, df=1))
    idx_hat = np.argmin(np.abs(psi_grid - s["psi_hat"]))

    # 4 curves
    print("Profile-EL...")
    prof_el = profile_el_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid=psi_grid,
        el_mode="el", use_reparam=True, n_restarts=n_restarts,
        verbose=True)
    print("Profile-AEL...")
    prof_ael = profile_el_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid=psi_grid,
        el_mode="ael", use_reparam=True, n_restarts=n_restarts,
        verbose=True)
    print("GOEL-EL...")
    goel_el, _ = goel_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid, el_mode="el")
    print("GOEL-AEL...")
    goel_ael, _ = goel_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid, el_mode="ael")

    curves = {
        "Profile-EL":  prof_el["stats"],
        "Profile-AEL": prof_ael["stats"],
        "GOEL-EL":     goel_el,
        "GOEL-AEL":    goel_ael,
    }

    print(f"\n{'Curve':15s} {'stat(psi_hat)':>13s} {'CI lo':>8s} {'CI hi':>8s}"
          f" {'width':>7s} {'finite':>8s}")
    print("-" * 65)
    for name, stats in curves.items():
        ci = _grid_ci(stats, psi_grid, cutoff)
        n_fin = int(np.sum(np.isfinite(stats)))
        w = ci[1] - ci[0] if np.isfinite(ci[0]) else np.nan
        print(f"{name:15s} {stats[idx_hat]:13.4f} {ci[0]:8.4f} {ci[1]:8.4f}"
              f" {w:7.4f} {n_fin:4d}/{len(stats)}")

    # Matched pair gaps
    for na, nb in [("Profile-AEL", "GOEL-AEL"), ("Profile-EL", "GOEL-EL")]:
        both = np.isfinite(curves[na]) & np.isfinite(curves[nb])
        if np.any(both):
            gap = np.max(np.abs(curves[na][both] - curves[nb][both]))
            print(f"  Max |{na} - {nb}| = {gap:.4f}")

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    styles = {"Profile-EL": ("b-", 2), "Profile-AEL": ("b--", 2),
              "GOEL-EL": ("r-", 2), "GOEL-AEL": ("r--", 2)}
    for name, stats in curves.items():
        ls, lw = styles[name]
        ax.plot(psi_grid, stats, ls, lw=lw, label=name)
    ax.axhline(cutoff, color='k', ls=':', lw=1, label="chi2 cutoff")
    ax.axvline(s["psi_hat"], color='gray', ls=':', lw=1, alpha=0.5)
    ax.set_xlabel("psi"); ax.set_ylabel("EL ratio statistic")
    ax.set_title("Experiment A: Apples-to-Apples")
    ax.legend(fontsize=8); ax.set_ylim(-0.5, max(cutoff * 3, 10))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig("exp_a_apples.png", dpi=150, bbox_inches="tight")
    print("  Saved exp_a_apples.png")

    return curves


def experiment_b_feasibility_map(seed=123, n=120, sigma=0.40, n_grid=41,
                                   n_restarts=5):
    """Experiment B: feasibility heatmap across methods and ψ values."""
    print("\n=== Experiment B: Feasibility Map ===")
    s = _setup_experiment(seed=seed, n=n, sigma=sigma, n_grid=n_grid)
    psi_grid = s["psi_grid"]

    # Profile curves (slow)
    print("Profile-EL...")
    prof_el = profile_el_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid=psi_grid,
        el_mode="el", use_reparam=True, n_restarts=n_restarts, verbose=True)
    print("Profile-AEL...")
    prof_ael = profile_el_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid=psi_grid,
        el_mode="ael", use_reparam=True, n_restarts=n_restarts, verbose=True)

    # GOEL curves (fast)
    goel_el, _ = goel_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid, el_mode="el")
    goel_ael, _ = goel_curve(
        s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
        s["d_in"], s["h1"], s["h2"], psi_grid, el_mode="ael")

    # Feasibility arrays
    feas = {
        "Profile-EL":  np.isfinite(prof_el["stats"]),
        "Profile-AEL": np.isfinite(prof_ael["stats"]),
        "GOEL-EL":     np.isfinite(goel_el),
        "GOEL-AEL":    np.isfinite(goel_ael),
    }
    all_stats = {
        "Profile-EL":  prof_el["stats"],
        "Profile-AEL": prof_ael["stats"],
        "GOEL-EL":     goel_el,
        "GOEL-AEL":    goel_ael,
    }

    print(f"\n{'Method':15s} {'feasible':>10s}")
    print("-" * 27)
    for name, ok in feas.items():
        print(f"{name:15s} {ok.sum():4d}/{len(ok)}")

    # Score norms at profile-optimized θ
    score_norms_el = np.full(len(psi_grid), np.nan)
    score_norms_ael = np.full(len(psi_grid), np.nan)
    for idx in range(len(psi_grid)):
        for tag, prof, norms in [("el", prof_el, score_norms_el),
                                  ("ael", prof_ael, score_norms_ael)]:
            if np.isfinite(prof["stats"][idx]):
                th = torch.tensor(prof["theta_opts"][idx], dtype=torch.float64)
                G = _score_matrix(th, s["X"], s["y"], s["sigma"],
                                   s["d_in"], s["h1"], s["h2"])
                norms[idx] = float(G.mean(dim=0).norm())

    # 4-panel plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Panel 1: feasibility indicator
    ax = axes[0, 0]
    names = list(feas.keys())
    for i, name in enumerate(names):
        ok = feas[name].astype(float)
        ax.scatter(psi_grid, np.full_like(psi_grid, i), c=ok,
                   cmap="RdYlGn", vmin=0, vmax=1, s=20, marker='s')
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("psi"); ax.set_title("Feasibility")

    # Panel 2: stat values
    ax = axes[0, 1]
    styles = {"Profile-EL": "b-", "Profile-AEL": "b--",
              "GOEL-EL": "r-", "GOEL-AEL": "r--"}
    for name, stats in all_stats.items():
        ax.plot(psi_grid, stats, styles[name], lw=1.5, label=name)
    cutoff = float(chi2.ppf(0.95, df=1))
    ax.axhline(cutoff, color='k', ls=':', lw=1)
    ax.set_ylim(-0.5, max(cutoff * 3, 10))
    ax.legend(fontsize=7); ax.set_xlabel("psi"); ax.set_title("Stat values")
    ax.grid(True, alpha=0.3)

    # Panel 3: score norms
    ax = axes[1, 0]
    ax.plot(psi_grid, score_norms_el, 'b-', lw=1.5, label="Profile-EL ||g_bar||")
    ax.plot(psi_grid, score_norms_ael, 'b--', lw=1.5, label="Profile-AEL ||g_bar||")
    ax.set_xlabel("psi"); ax.set_title("Score mean norms at theta_opt")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Panel 4: stat comparison (Profile-AEL vs GOEL-AEL)
    ax = axes[1, 1]
    both = np.isfinite(prof_ael["stats"]) & np.isfinite(goel_ael)
    if np.any(both):
        ax.plot(psi_grid[both], prof_ael["stats"][both] - goel_ael[both],
                'g-', lw=1.5)
    ax.axhline(0, color='k', ls=':', lw=1)
    ax.set_xlabel("psi"); ax.set_title("Profile-AEL minus GOEL-AEL")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Experiment B: Feasibility Map", fontsize=13)
    fig.tight_layout()
    plt.savefig("exp_b_feasibility.png", dpi=150, bbox_inches="tight")
    print("  Saved exp_b_feasibility.png")


def experiment_c_branch_sensitivity(seed=123, n=120, sigma=0.40,
                                      n_psi=5, el_mode="ael"):
    """Experiment C: test whether different start strategies converge to same stat."""
    print("\n=== Experiment C: Branch Sensitivity ===")
    s = _setup_experiment(seed=seed, n=n, sigma=sigma)
    theta_hat_np = s["theta_hat"].detach().cpu().numpy()

    ci_res = ifel_ci_from_values(s["v"], alpha=0.05, el_mode="el_then_ael")
    ci_lo, ci_hi = ci_res["ci"]
    span = ci_hi - ci_lo

    psi_values = [
        s["psi_hat"],
        0.5 * (s["psi_hat"] + ci_lo),
        0.5 * (s["psi_hat"] + ci_hi),
        ci_lo - 0.1 * span,
        ci_hi + 0.1 * span,
    ]

    print(f"\n{'psi':>10s} {'warm':>8s} {'sym(5)':>8s} {'sym(10)':>8s}"
          f" {'spread':>8s}")
    print("-" * 50)

    for psi in psi_values:
        stats = []
        for sym, nr in [(False, 1), (True, 5), (True, 10)]:
            stat, _, _ = profile_el_at_psi_reparam(
                psi, theta_hat_np, s["X"], s["y"], s["sigma"], s["x_star"],
                s["d_in"], s["h1"], s["h2"], el_mode=el_mode,
                n_restarts=nr, use_symmetry_starts=sym, seed=seed)
            stats.append(stat)
        finite = [s for s in stats if np.isfinite(s)]
        spread = max(finite) - min(finite) if len(finite) >= 2 else np.nan
        print(f"{psi:10.4f} {stats[0]:8.4f} {stats[1]:8.4f} {stats[2]:8.4f}"
              f" {spread:8.4f}")


def experiment_d_increasing_n(n_values=(80, 120, 250, 500), seed=123,
                                sigma=0.40, el_mode="ael", n_grid=41):
    """Experiment D: confirm GOEL-AEL approaches profile-AEL as n grows."""
    print("\n=== Experiment D: Increasing-n Study ===")
    d_in, h1, h2 = 1, 2, 2

    print("Fitting teacher...")
    theta_true = fit_teacher(d_in, h1, h2, seed=seed)

    print(f"\n{'n':>5s} {'max_gap':>10s} {'CI_lo_gap':>10s} {'CI_hi_gap':>10s}"
          f" {'prof_fin':>10s} {'goel_fin':>10s}")
    print("-" * 60)

    for n_val in n_values:
        X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                              n=n_val, sigma=sigma)
        theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed,
                                 n_restarts=3)
        x_star = axis_point(0.0, d_in=d_in)

        # Build local grid
        ifel = compute_ifel_pseudovalues(
            theta_hat, X, y, x_star, sigma, d_in, h1, h2,
            variant="score", ridge=1e-10, adjoint_solver="ridge")
        v = ifel["v"].detach().cpu().numpy()
        se = np.std(v) / np.sqrt(n_val)
        psi_hat = float(net_output(theta_hat, x_star, d_in, h1, h2))
        psi_grid = psi_hat + np.linspace(-4, 4, n_grid) * se
        psi_grid = np.sort(np.unique(np.r_[psi_grid, psi_hat]))

        # Profile-AEL
        prof = profile_el_curve(
            theta_hat, X, y, sigma, x_star, d_in, h1, h2,
            psi_grid=psi_grid, el_mode=el_mode, use_reparam=True,
            n_restarts=3, verbose=False)
        # GOEL-AEL
        goel_stats, _ = goel_curve(
            theta_hat, X, y, sigma, x_star, d_in, h1, h2,
            psi_grid, el_mode="el_then_ael" if el_mode == "ael" else el_mode)

        cutoff = float(chi2.ppf(0.95, df=1))
        prof_ci = _grid_ci(prof["stats"], psi_grid, cutoff)
        goel_ci = _grid_ci(goel_stats, psi_grid, cutoff)

        both = np.isfinite(prof["stats"]) & np.isfinite(goel_stats)
        max_gap = np.max(np.abs(prof["stats"][both] - goel_stats[both])) if np.any(both) else np.nan
        ci_lo_gap = abs(prof_ci[0] - goel_ci[0]) if np.isfinite(prof_ci[0]) and np.isfinite(goel_ci[0]) else np.nan
        ci_hi_gap = abs(prof_ci[1] - goel_ci[1]) if np.isfinite(prof_ci[1]) and np.isfinite(goel_ci[1]) else np.nan
        n_prof = int(np.sum(np.isfinite(prof["stats"])))
        n_goel = int(np.sum(np.isfinite(goel_stats)))

        print(f"{n_val:5d} {max_gap:10.4f} {ci_lo_gap:10.4f} {ci_hi_gap:10.4f}"
              f" {n_prof:4d}/{len(psi_grid):3d}  {n_goel:4d}/{len(psi_grid):3d}")


# ── Coverage study (Experiment E) ─────────────────────────────────────

def _coverage_trial_worker(task):
    """Single MC trial for coverage study (multiprocessing-safe).

    Reports both Bartlett-corrected (BC) and uncorrected coverage for
    GOEL and Profile EL.
    """
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    seed = task["seed"]
    n_val = task["n"]
    sigma = task["sigma"]
    theta_true = torch.as_tensor(task["theta_true"])
    d_in, h1, h2 = task["d_in"], task["h1"], task["h2"]
    n_restarts = task.get("n_restarts", 2)
    n_grid = task.get("n_grid", 21)

    X, y = generate_data(theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
                          n=n_val, sigma=sigma)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 10000)
    x_star = axis_point(0.0, d_in=d_in)
    psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))

    result = {"seed": seed, "n": n_val}

    # GOEL-AEL CI: both with and without Bartlett correction
    b_bartlett = {}  # alpha -> bartlett factor
    for alpha in [0.05, 0.10]:
        for bc_tag, bc_flag in [("", False), ("_bc", True)]:
            key_c = f"goel{bc_tag}_covered_{alpha}"
            key_w = f"goel{bc_tag}_width_{alpha}"
            try:
                ifel = compute_ifel_pseudovalues(
                    theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                    variant="score", ridge=1e-10, adjoint_solver="ridge")
                v = ifel["v"].detach().cpu().numpy()
                ci_res = ifel_ci_from_values(v, alpha=alpha,
                                              el_mode="el_then_ael",
                                              bartlett=bc_flag)
                ci = ci_res["ci"]
                result[key_c] = bool(ci[0] <= psi_true <= ci[1])
                result[key_w] = (ci[1] - ci[0]
                                 if (np.isfinite(ci[0]) and
                                     np.isfinite(ci[1])) else np.nan)
                if bc_flag:
                    b_bartlett[alpha] = ci_res.get("b_bartlett", np.nan)
            except Exception:
                result[key_c] = False
                result[key_w] = np.nan

    # Profile-AEL CI: both with and without Bartlett correction
    skip_profile = task.get("skip_profile", False)
    result["prof_success"] = False
    for alpha in [0.05, 0.10]:
        for bc_tag in ["", "_bc"]:
            result[f"prof{bc_tag}_covered_{alpha}"] = False
            result[f"prof{bc_tag}_width_{alpha}"] = np.nan
    if not skip_profile:
        try:
            prof = profile_el_curve(
                theta_hat, X, y, sigma, x_star, d_in, h1, h2,
                n_grid=n_grid, el_mode="ael", use_reparam=True,
                use_symmetry_starts=True, n_restarts=n_restarts,
                verbose=False, seed=seed)
            psi_grid = prof["psi_grid"]
            prof_stats = prof["stats"]
            result["prof_success"] = True
            for alpha in [0.05, 0.10]:
                cutoff_plain = float(chi2.ppf(1.0 - alpha, df=1))
                b = b_bartlett.get(alpha, np.nan)
                cutoff_bc = (cutoff_plain * (1.0 + b / n_val)
                             if np.isfinite(b) else cutoff_plain)
                for bc_tag, cutoff in [("", cutoff_plain), ("_bc", cutoff_bc)]:
                    inside = np.isfinite(prof_stats) & (prof_stats <= cutoff)
                    if np.any(inside):
                        ci = (float(psi_grid[inside].min()),
                              float(psi_grid[inside].max()))
                        result[f"prof{bc_tag}_covered_{alpha}"] = bool(
                            ci[0] <= psi_true <= ci[1])
                        result[f"prof{bc_tag}_width_{alpha}"] = ci[1] - ci[0]
        except Exception:
            pass

    return result


def experiment_e_coverage(M=200, n_values=(120, 250, 500, 2000), n_jobs=8,
                           sigma=0.40, seed=123, skip_profile=False):
    """Experiment E: MC coverage study comparing GOEL vs Profile, +/- Bartlett."""
    print("\n=== Experiment E: Coverage Study ===")
    d_in, h1, h2 = 1, 2, 2

    print("Fitting teacher...")
    theta_true = fit_teacher(d_in, h1, h2, seed=seed)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    methods = [("GOEL", "goel"), ("GOEL-BC", "goel_bc")]
    if not skip_profile:
        methods += [("Profile", "prof"), ("Profile-BC", "prof_bc")]

    for n_val in n_values:
        print(f"\n--- n={n_val}, M={M}, workers={n_jobs} ---")
        tasks = [{"seed": m, "n": n_val, "sigma": sigma,
                  "theta_true": theta_true_list,
                  "d_in": d_in, "h1": h1, "h2": h2,
                  "skip_profile": skip_profile}
                 for m in range(M)]

        results = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(pool.imap_unordered(
                    _coverage_trial_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                results.append(out)

        # Aggregate
        for alpha in [0.05, 0.10]:
            nominal = 1.0 - alpha
            print(f"  alpha={alpha}: nominal={nominal:.0%}")
            for label, key_prefix in methods:
                cov = np.mean([r[f"{key_prefix}_covered_{alpha}"]
                               for r in results])
                ws = [r[f"{key_prefix}_width_{alpha}"] for r in results
                      if np.isfinite(r.get(f"{key_prefix}_width_{alpha}",
                                           np.nan))]
                med_w = np.median(ws) if ws else np.nan
                print(f"    {label:12s} coverage = {cov:.1%}  "
                      f"median width = {med_w:.4f}")

        if not skip_profile:
            fail_rate = np.mean([not r["prof_success"] for r in results])
            print(f"  Profile failure rate: {fail_rate:.1%}")


# ── Section 11: Benchmark ladder (Phase 5) ────────────────────────────

def run_benchmark_ladder(seed=123, n=120, sigma=0.40,
                          model_sizes=((1, 1), (2, 1), (2, 2)),
                          el_mode="ael", n_grid=41):
    """Validate on progressively harder models."""
    print("\n=== Benchmark Ladder ===")
    d_in = 1

    for h1, h2 in model_sizes:
        p = n_params(d_in, h1, h2)
        print(f"\n--- h1={h1}, h2={h2}, p={p} ---")

        s = _setup_experiment(seed=seed, n=n, sigma=sigma,
                               d_in=d_in, h1=h1, h2=h2, n_grid=n_grid)
        psi_grid = s["psi_grid"]
        cutoff = float(chi2.ppf(0.95, df=1))

        # Profile-AEL
        prof = profile_el_curve(
            s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
            d_in, h1, h2, psi_grid=psi_grid, el_mode=el_mode,
            use_reparam=True, n_restarts=5, verbose=True)
        # GOEL-AEL
        goel_stats, _ = goel_curve(
            s["theta_hat"], s["X"], s["y"], s["sigma"], s["x_star"],
            d_in, h1, h2, psi_grid,
            el_mode="el_then_ael" if el_mode == "ael" else el_mode)

        prof_ci = _grid_ci(prof["stats"], psi_grid, cutoff)
        goel_ci = _grid_ci(goel_stats, psi_grid, cutoff)

        both = np.isfinite(prof["stats"]) & np.isfinite(goel_stats)
        max_gap = np.max(np.abs(prof["stats"][both] - goel_stats[both])) if np.any(both) else np.nan
        n_prof = int(np.sum(np.isfinite(prof["stats"])))
        n_goel = int(np.sum(np.isfinite(goel_stats)))

        idx_hat = np.argmin(np.abs(psi_grid - s["psi_hat"]))
        print(f"  stat(psi_hat): profile={prof['stats'][idx_hat]:.4f}, "
              f"goel={goel_stats[idx_hat]:.4f}")
        print(f"  Profile CI: [{prof_ci[0]:.4f}, {prof_ci[1]:.4f}]")
        print(f"  GOEL CI:    [{goel_ci[0]:.4f}, {goel_ci[1]:.4f}]")
        print(f"  Max |profile - GOEL| = {max_gap:.4f}")
        print(f"  Finite: profile={n_prof}/{len(psi_grid)}, "
              f"goel={n_goel}/{len(psi_grid)}")

        # Coverage check
        prof_cov = prof_ci[0] <= s["psi_true"] <= prof_ci[1]
        goel_cov = goel_ci[0] <= s["psi_true"] <= goel_ci[1]
        print(f"  psi_true covered: profile={prof_cov}, goel={goel_cov}")


# ── CLI entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "benchmark"

    if cmd == "benchmark":
        run_benchmark()
    elif cmd == "exp_a":
        experiment_a_apples_to_apples()
    elif cmd == "exp_b":
        experiment_b_feasibility_map()
    elif cmd == "exp_c":
        experiment_c_branch_sensitivity()
    elif cmd == "exp_d":
        experiment_d_increasing_n()
    elif cmd == "exp_e":
        M = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
        experiment_e_coverage(M=M, n_jobs=jobs)
    elif cmd == "ladder":
        run_benchmark_ladder()
    else:
        print(f"Unknown command: {cmd}")
        print("Usage: python numerical_el.py [benchmark|exp_a|exp_b|exp_c|exp_d|exp_e|ladder]")
        sys.exit(1)

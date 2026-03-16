"""IFEL core: influence-based empirical likelihood for neural networks.

The five steps:
    1. fit theta_hat accurately          (see optimizers.py)
    2. compute g_i, A_hat, r_x           (_score_matrix, _bread_matrix, _psi_grad_hess)
    3. solve A_hat^T s_x = r_x           (_solve_ifel_adjoint)
    4. form v_i                           (compute_ifel_pseudovalues)
    5. run 1D EL                          (el_ratio_mean_1d, ifel_ci_from_values, ifel_ci)
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import chi2

try:
    from torch.func import vmap, grad as func_grad, hessian as func_hessian
    HAS_TORCH_FUNC = True
except Exception:
    HAS_TORCH_FUNC = False

torch.set_default_dtype(torch.double)

DEFAULT_ACTIVATION = "softplus"


# ── Network model ──────────────────────────────────────────────────────

def _apply_activation(z, activation=DEFAULT_ACTIVATION):
    if activation == "softplus": return F.softplus(z)
    if activation == "gelu":     return F.gelu(z)
    if activation == "tanh":     return torch.tanh(z)
    if activation == "relu":     return F.relu(z)
    raise ValueError(f"Unsupported activation: {activation}")


def n_params(d_in, h1, h2):
    return h1 * d_in + h1 + h2 * h1 + h2 + h2 + 1


def pack_theta(W1, b1, W2, b2, W3, b3):
    return torch.cat([W1.reshape(-1), b1.reshape(-1),
                      W2.reshape(-1), b2.reshape(-1),
                      W3.reshape(-1), b3.reshape(-1)])


def unpack_theta(theta, d_in, h1, h2):
    idx = 0
    W1 = theta[idx:idx + h1 * d_in].reshape(h1, d_in); idx += h1 * d_in
    b1 = theta[idx:idx + h1];                           idx += h1
    W2 = theta[idx:idx + h2 * h1].reshape(h2, h1);     idx += h2 * h1
    b2 = theta[idx:idx + h2];                           idx += h2
    W3 = theta[idx:idx + h2].reshape(1, h2);            idx += h2
    b3 = theta[idx:idx + 1]
    return W1, b1, W2, b2, W3, b3


def _hidden_states(theta, X, d_in, h1, h2, activation=DEFAULT_ACTIVATION):
    W1, b1, W2, b2, _, _ = unpack_theta(theta, d_in, h1, h2)
    a1 = X @ W1.T + b1
    z1 = _apply_activation(a1, activation)
    a2 = z1 @ W2.T + b2
    z2 = _apply_activation(a2, activation)
    return a1, z1, a2, z2


def net_output(theta, x, d_in, h1, h2, activation=DEFAULT_ACTIVATION):
    W1, b1, W2, b2, W3, b3 = unpack_theta(theta, d_in, h1, h2)
    z1 = _apply_activation(W1 @ x + b1, activation)
    z2 = _apply_activation(W2 @ z1 + b2, activation)
    return (W3 @ z2).squeeze() + b3.squeeze()


def batch_outputs(theta, X, d_in, h1, h2, activation=DEFAULT_ACTIVATION):
    _, _, _, z2 = _hidden_states(theta, X, d_in, h1, h2, activation)
    _, _, _, _, W3, b3 = unpack_theta(theta, d_in, h1, h2)
    return (z2 @ W3.T).squeeze(-1) + b3.squeeze()


def negloglik_i(theta, x, y, sigma, d_in, h1, h2,
                activation=DEFAULT_ACTIVATION):
    resid = y - net_output(theta, x, d_in, h1, h2, activation)
    return 0.5 * resid.pow(2) / (sigma ** 2)


def negloglik_batch(theta, X, y, sigma, d_in, h1, h2,
                    activation=DEFAULT_ACTIVATION):
    preds = batch_outputs(theta, X, d_in, h1, h2, activation)
    return 0.5 * torch.mean((y - preds) ** 2) / (sigma ** 2)


def negloglik_weighted(theta, X, y, w, sigma, d_in, h1, h2,
                       activation=DEFAULT_ACTIVATION):
    w = torch.as_tensor(w, dtype=theta.dtype, device=theta.device).reshape(-1)
    sw = torch.sum(w)
    if float(sw) <= 0.0:
        raise ValueError("Weighted loss requires positive total weight.")
    w = w / sw
    preds = batch_outputs(theta, X, d_in, h1, h2, activation)
    return 0.5 * torch.sum(w * (y - preds) ** 2) / (sigma ** 2)


def make_spd(M, ridge=1e-8):
    M = 0.5 * (M + M.T)
    evals, evecs = torch.linalg.eigh(M)
    eps = ridge * max(float(evals.max()), 1.0)
    evals = torch.clamp(evals, min=eps)
    return evecs @ torch.diag(evals) @ evecs.T


def _normalize_simplex_weights(weights, n, *, dtype, device):
    if weights is None:
        return torch.full((n,), 1.0 / n, dtype=dtype, device=device)
    w = torch.as_tensor(weights, dtype=dtype, device=device).reshape(-1)
    if w.numel() != n:
        raise ValueError(f"Expected {n} weights, got {w.numel()}.")
    sw = torch.sum(w)
    if float(sw) <= 0.0:
        raise ValueError("Weights must have positive total mass.")
    return w / sw


# ── Step 2: compute g_i, A_hat, r_x ───────────────────────────────────

def _psi_grad_hess(theta, x_star, d_in, h1, h2,
                   activation=DEFAULT_ACTIVATION, need_hess=False):
    th = theta.detach().clone().requires_grad_(True)
    psi = net_output(th, x_star, d_in, h1, h2, activation)
    g = torch.autograd.grad(psi, th, create_graph=need_hess)[0]
    if not need_hess:
        return psi.detach(), g.detach(), None
    H = torch.autograd.functional.hessian(
        lambda v: net_output(v, x_star, d_in, h1, h2, activation),
        th.detach()).detach()
    return psi.detach(), g.detach(), H


def _score_matrix(theta_hat, X, y, sigma, d_in, h1, h2,
                  activation=DEFAULT_ACTIVATION):
    if HAS_TORCH_FUNC:
        def li(th, x_i, y_i):
            return negloglik_i(th, x_i, y_i, sigma, d_in, h1, h2, activation)
        return vmap(func_grad(li), in_dims=(None, 0, 0))(
            theta_hat, X, y).detach()
    rows = []
    for i in range(X.shape[0]):
        th = theta_hat.clone().detach().requires_grad_(True)
        l = negloglik_i(th, X[i], y[i], sigma, d_in, h1, h2, activation)
        rows.append(torch.autograd.grad(l, th)[0].detach())
    return torch.stack(rows, dim=0)


def _bread_matrix(theta_hat, X, y, sigma, d_in, h1, h2,
                  variant="score", activation=DEFAULT_ACTIVATION,
                  weights=None):
    n = X.shape[0]
    w = _normalize_simplex_weights(
        weights, n, dtype=theta_hat.dtype, device=theta_hat.device)

    if variant == "score":
        if HAS_TORCH_FUNC:
            def mean_loss(th):
                return negloglik_weighted(
                    th, X, y, w, sigma, d_in, h1, h2, activation)
            A = func_hessian(mean_loss)(theta_hat).detach()
            return 0.5 * (A + A.T)
        H = torch.autograd.functional.hessian(
            lambda th: negloglik_weighted(
                th, X, y, w, sigma, d_in, h1, h2, activation),
            theta_hat).detach()
        return 0.5 * (H + H.T)

    if variant == "gauss_newton":
        if HAS_TORCH_FUNC:
            def f_i(th, x_i):
                return net_output(th, x_i, d_in, h1, h2, activation)
            jac_i = vmap(func_grad(f_i), in_dims=(None, 0))(
                theta_hat, X).detach()
            A = jac_i.T @ (w[:, None] * jac_i) / (sigma ** 2)
            return 0.5 * (A + A.T)
        p = theta_hat.numel()
        A = torch.zeros(p, p, dtype=theta_hat.dtype, device=theta_hat.device)
        for i in range(n):
            th = theta_hat.clone().detach().requires_grad_(True)
            fi = net_output(th, X[i], d_in, h1, h2, activation)
            ji = torch.autograd.grad(fi, th)[0].detach()
            A += w[i] * torch.outer(ji, ji) / (sigma ** 2)
        return 0.5 * (A + A.T)

    raise ValueError(f"Unknown IFEL variant: {variant}")


# ── Step 3: solve A_hat^T s_x = r_x ───────────────────────────────────

def _solve_ifel_adjoint(A, r, ridge=1e-10, solver="ridge",
                        trunc_tau=1e-8, return_info=False):
    """Solve A s = r with regularization.

    Both solvers clamp eigenvalues to be positive before inverting,
    so the solve is well-defined even when A is indefinite (as happens
    with the score/Hessian variant near neural net saddle directions).

    "ridge":          clamp eigenvalues to >= ridge * scale, then invert.
    "truncated_pinv": zero out eigenvalues below threshold, invert the rest.
    """
    p = A.shape[0]
    A_sym = 0.5 * (A + A.T)
    evals, evecs = torch.linalg.eigh(A_sym)

    lam_min = float(evals.min())
    lam_max = float(evals.max())
    rel_neg_curv = abs(min(lam_min, 0.0)) / max(lam_max, 1e-30)
    scale = max(abs(lam_max), 1.0)
    eps = ridge * scale

    info = {
        "solver": solver,
        "ridge_eps": eps,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "relative_negative_curvature": rel_neg_curv,
        "modes_kept": p,
        "modes_total": p,
        "trunc_threshold": None,
    }

    if solver == "ridge":
        # Clamp eigenvalues to at least eps, then invert via eigendecomposition
        evals_reg = torch.clamp(evals, min=eps)
        s = evecs @ ((evecs.T @ r) / evals_reg)
        info["lambda_min_regularized"] = float(evals_reg.min())
    elif solver in ("truncated", "truncated_pinv"):
        threshold = max(float(trunc_tau) * max(lam_max, 1.0), eps)
        keep = evals >= threshold
        inv_evals = torch.where(keep, 1.0 / evals, torch.zeros_like(evals))
        s = evecs @ (inv_evals * (evecs.T @ r))
        info["modes_kept"] = int(keep.sum().item())
        info["trunc_threshold"] = threshold
    else:
        raise ValueError(f"Unknown adjoint solver: {solver}")

    if return_info:
        return s, info
    return s


# ── Step 4: form v_i ──────────────────────────────────────────────────

def compute_ifel_pseudovalues(theta_hat, X, y, x_star, sigma,
                              d_in, h1, h2,
                              variant="gauss_newton", ridge=1e-10,
                              adjoint_solver="ridge", trunc_tau=1e-8,
                              activation=DEFAULT_ACTIVATION,
                              center=True):
    n = X.shape[0]
    base_w = torch.full((n,), 1.0 / n, dtype=theta_hat.dtype,
                        device=theta_hat.device)
    return compute_ifel_pseudovalues_at_base(
        theta_hat, base_w, X, y, x_star, sigma, d_in, h1, h2,
        variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
        trunc_tau=trunc_tau, activation=activation, center=center)


def compute_ifel_pseudovalues_at_base(theta_base, base_w, X, y, x_star, sigma,
                                      d_in, h1, h2,
                                      variant="gauss_newton", ridge=1e-10,
                                      adjoint_solver="ridge", trunc_tau=1e-8,
                                      activation=DEFAULT_ACTIVATION,
                                      center=True):
    n = X.shape[0]
    w = _normalize_simplex_weights(
        base_w, n, dtype=theta_base.dtype, device=theta_base.device)

    psi_base, r_x, _ = _psi_grad_hess(
        theta_base, x_star, d_in, h1, h2, activation, need_hess=False)
    g = _score_matrix(theta_base, X, y, sigma, d_in, h1, h2, activation)
    A = _bread_matrix(
        theta_base, X, y, sigma, d_in, h1, h2,
        variant=variant, activation=activation, weights=w)
    s_x, solve_info = _solve_ifel_adjoint(
        A, r_x, ridge=ridge, solver=adjoint_solver,
        trunc_tau=trunc_tau, return_info=True)

    phi = -(g @ s_x)
    phi_bar = torch.dot(w, phi)
    if center:
        v = float(psi_base) + (phi - phi_bar)
    else:
        v = float(psi_base) + phi

    weighted_score = torch.sum(w[:, None] * g, dim=0)
    return {
        "psi_hat": float(psi_base),
        "psi_base": float(psi_base),
        "r_x": r_x,
        "scores": g,
        "weighted_scores": weighted_score,
        "weighted_score_norm": float(weighted_score.norm()),
        "bread": A,
        "s_x": s_x,
        "phi": phi,
        "phi_bar": float(phi_bar),
        "phi_centered": phi - phi_bar,
        "v": v,
        "base_w": w,
        "variant": variant,
        "centered": center,
        "adjoint_solver": adjoint_solver,
        "trunc_tau": trunc_tau,
        "solve_info": solve_info,
    }


# ── Step 5: 1D EL ─────────────────────────────────────────────────────

def _solve_el_eta_1d(d, tol=1e-12, max_iter=200):
    d = np.asarray(d, dtype=np.float64)
    pos, neg = d[d > 0.0], d[d < 0.0]
    if pos.size == 0 or neg.size == 0:
        return False, np.nan, "no_sign_change"

    lb = np.max(-1.0 / pos)
    ub = np.min(-1.0 / neg)
    if not np.isfinite(lb) or not np.isfinite(ub) or lb >= ub:
        return False, np.nan, "bad_domain"

    width = ub - lb
    eps = 1e-12 * max(width, 1.0)
    lo, hi = lb + eps, ub - eps
    if lo >= hi:
        return False, np.nan, "empty_domain"

    def F(eta):
        return np.sum(d / (1.0 + eta * d))

    f_lo, f_hi = F(lo), F(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return False, np.nan, "non_finite_endpoint"

    if f_lo < 0.0 or f_hi > 0.0:
        for _ in range(8):
            eps *= 10.0
            lo, hi = lb + eps, ub - eps
            if lo >= hi:
                break
            f_lo, f_hi = F(lo), F(hi)
            if (np.isfinite(f_lo) and np.isfinite(f_hi)
                    and f_lo >= 0.0 and f_hi <= 0.0):
                break
        else:
            return False, np.nan, "no_bracket"
        if not (np.isfinite(f_lo) and np.isfinite(f_hi)
                and f_lo >= 0.0 and f_hi <= 0.0):
            return False, np.nan, "no_bracket"

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = F(mid)
        if not np.isfinite(f_mid):
            return False, np.nan, "non_finite_mid"
        if abs(f_mid) <= tol:
            return True, float(mid), "ok"
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid

    return True, float(0.5 * (lo + hi)), "max_iter"


def el_ratio_mean_1d(v, psi, mode="el", a_n=None):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.size
    d = v - float(psi)

    if mode not in ("el", "ael"):
        raise ValueError(f"Unknown mode: {mode}")

    # Convex-hull margin: how far psi is inside [min(v), max(v)]
    v_min, v_max = float(np.min(v)), float(np.max(v))
    hull_margin = min(float(psi) - v_min, v_max - float(psi))

    d_use = d
    if mode == "el":
        if not (v_min < psi < v_max):
            return {"success": False, "stat": np.inf, "eta": np.nan,
                    "weights": None, "mode_used": "el",
                    "message": "outside_convex_hull",
                    "hull_margin": hull_margin,
                    "max_weight": np.nan, "ess": np.nan}
    else:
        if a_n is None:
            a_n = max(1.0, 0.5 * math.log(max(n, 2)))
        d_aug = -a_n * np.mean(d)
        d_use = np.concatenate([d, np.array([d_aug], dtype=np.float64)])

    if np.max(np.abs(d_use)) < 1e-14:
        w = np.ones_like(d_use) / d_use.size
        return {"success": True, "stat": 0.0, "eta": 0.0, "weights": w,
                "mode_used": mode, "message": "degenerate_zero",
                "hull_margin": hull_margin,
                "max_weight": 1.0 / d_use.size, "ess": float(d_use.size)}

    ok, eta, msg = _solve_el_eta_1d(d_use)
    if not ok:
        return {"success": False, "stat": np.inf, "eta": np.nan,
                "weights": None, "mode_used": mode, "message": msg,
                "hull_margin": hull_margin,
                "max_weight": np.nan, "ess": np.nan}

    denom = 1.0 + eta * d_use
    if np.any(denom <= 0.0):
        return {"success": False, "stat": np.inf, "eta": np.nan,
                "weights": None, "mode_used": mode,
                "message": "nonpositive_denom",
                "hull_margin": hull_margin,
                "max_weight": np.nan, "ess": np.nan}

    stat = 2.0 * float(np.sum(np.log(denom)))
    w = 1.0 / (d_use.size * denom)
    max_weight = float(np.max(w))
    ess = 1.0 / float(np.sum(w ** 2))  # effective sample size
    return {"success": True, "stat": stat, "eta": float(eta),
            "weights": w, "mode_used": mode, "message": "ok",
            "hull_margin": hull_margin,
            "max_weight": max_weight, "ess": ess}


def _el_ratio_mean_1d_with_fallback(v, psi, mode="el_then_ael"):
    if mode == "el_then_ael":
        res = el_ratio_mean_1d(v, psi, mode="el")
        if res["success"]:
            return res
        return el_ratio_mean_1d(v, psi, mode="ael")
    return el_ratio_mean_1d(v, psi, mode=mode)


def _invert_stat_curve(stat_fn, center, left, right, cutoff,
                       n_grid=120, tol=1e-6):
    center_val = stat_fn(center) - cutoff
    if not np.isfinite(center_val) or center_val > 0.0:
        return np.nan, np.nan

    def _bisect(a, b):
        fa, fb = stat_fn(a) - cutoff, stat_fn(b) - cutoff
        if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb > 0:
            return np.nan
        lo, hi, flo = a, b, fa
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fm = stat_fn(mid) - cutoff
            if not np.isfinite(fm):
                return np.nan
            if abs(fm) <= tol or abs(hi - lo) <= tol:
                return float(mid)
            if flo * fm <= 0:
                hi = mid
            else:
                lo, flo = mid, fm
        return float(0.5 * (lo + hi))

    lo_out = np.nan
    left_grid = np.linspace(left, center, n_grid)
    left_vals = np.array([stat_fn(t) - cutoff for t in left_grid])
    for i in range(len(left_grid) - 1):
        fa, fb = left_vals[i], left_vals[i + 1]
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0:
            lo_out = _bisect(left_grid[i], left_grid[i + 1])
            break

    hi_out = np.nan
    right_grid = np.linspace(center, right, n_grid)
    right_vals = np.array([stat_fn(t) - cutoff for t in right_grid])
    for i in range(len(right_grid) - 1):
        fa, fb = right_vals[i], right_vals[i + 1]
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0:
            hi_out = _bisect(right_grid[i], right_grid[i + 1])
            break

    return lo_out, hi_out


def ifel_ci_from_values(v, alpha=0.05, el_mode="el", bartlett=True):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.size
    center = float(np.mean(v))
    cutoff = float(chi2.ppf(1.0 - alpha, df=1))
    sd = float(np.std(v))

    # Bartlett correction factor (DiCiccio, Hall & Romano 1991)
    phi = v - center
    mu2 = float(np.mean(phi**2))
    mu3 = float(np.mean(phi**3))
    mu4 = float(np.mean(phi**4))
    b_bartlett = np.nan
    if bartlett and mu2 > 1e-30:
        b_bartlett = 0.5 * mu4 / mu2**2 - (1.0 / 3.0) * mu3**2 / mu2**3
        cutoff *= (1.0 + b_bartlett / n)

    # Track EL vs AEL usage at the CI endpoints
    el_diag = {"n_el": 0, "n_ael": 0, "n_fail": 0}

    def stat_fn(psi):
        res = _el_ratio_mean_1d_with_fallback(v, psi, mode=el_mode)
        if res["success"]:
            if res["mode_used"] == "el":
                el_diag["n_el"] += 1
            else:
                el_diag["n_ael"] += 1
        else:
            el_diag["n_fail"] += 1
        return float(res["stat"]) if res["success"] else np.inf

    # Adaptive bracket: start at 4 sd, expand until stat > cutoff on both sides
    if el_mode == "el":
        left = float(np.min(v) + 1e-12 * max(np.ptp(v), 1.0))
        right = float(np.max(v) - 1e-12 * max(np.ptp(v), 1.0))
    else:
        span = max(4.0 * sd, 0.5)
        left, right = center - span, center + span
        for _ in range(10):
            expand = False
            if stat_fn(left) < cutoff + 1.0:
                left -= span
                expand = True
            if stat_fn(right) < cutoff + 1.0:
                right += span
                expand = True
            if not expand:
                break
            span *= 1.5

    ci_lo, ci_hi = _invert_stat_curve(stat_fn, center, left, right, cutoff)

    # Diagnostics at the CI center (psi = center)
    center_res = el_ratio_mean_1d(v, center,
                                   mode="el" if el_mode != "ael" else "ael")
    n_total = el_diag["n_el"] + el_diag["n_ael"] + el_diag["n_fail"]
    frac_ael = el_diag["n_ael"] / max(n_total, 1)

    return {
        "ci": (ci_lo, ci_hi), "cutoff": cutoff,
        "v_mean": center, "v_std": sd, "el_mode": el_mode,
        "b_bartlett": b_bartlett,
        "n_el_evals": el_diag["n_el"],
        "n_ael_evals": el_diag["n_ael"],
        "n_fail_evals": el_diag["n_fail"],
        "frac_ael": frac_ael,
        "center_hull_margin": center_res.get("hull_margin", np.nan),
        "center_max_weight": center_res.get("max_weight", np.nan),
        "center_ess": center_res.get("ess", np.nan),
        "center_eta": center_res.get("eta", np.nan),
        "bracket": (left, right),
    }


def ifel_ci(theta_hat, X, y, x_star, sigma, d_in, h1, h2,
            alpha=0.05, variant="gauss_newton", ridge=1e-10,
            adjoint_solver="ridge", trunc_tau=1e-8,
            el_mode="el", activation=DEFAULT_ACTIVATION,
            center=True, bartlett=True):
    n = X.shape[0]
    ifel = compute_ifel_pseudovalues(
        theta_hat, X, y, x_star, sigma, d_in, h1, h2,
        variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
        trunc_tau=trunc_tau, activation=activation,
        center=center)
    v = ifel["v"].detach().cpu().numpy()
    ci_out = ifel_ci_from_values(v, alpha=alpha, el_mode=el_mode,
                                    bartlett=bartlett)

    # Expose solve and score-balance diagnostics
    solve = ifel["solve_info"]
    g_bar_norm = float(ifel["scores"].mean(dim=0).norm())
    A_evals = torch.linalg.eigvalsh(0.5 * (ifel["bread"] + ifel["bread"].T))
    cond_A = float(A_evals[-1]) / max(abs(float(A_evals[0])), 1e-30)

    return {
        "ci": ci_out["ci"], "cutoff": ci_out["cutoff"],
        "psi_hat": ifel["psi_hat"], "v_mean": ci_out["v_mean"],
        "ifel": ifel, "el_mode": el_mode,
        "b_bartlett": ci_out["b_bartlett"],
        # EL diagnostics
        "n_el_evals": ci_out["n_el_evals"],
        "n_ael_evals": ci_out["n_ael_evals"],
        "frac_ael": ci_out["frac_ael"],
        "center_hull_margin": ci_out["center_hull_margin"],
        "center_max_weight": ci_out["center_max_weight"],
        "center_ess": ci_out["center_ess"],
        "center_eta": ci_out["center_eta"],
        "bracket": ci_out["bracket"],
        # Score-balance diagnostics
        "g_bar_norm": g_bar_norm,
        "phi_bar": ifel["phi_bar"],
        # Adjoint solve diagnostics
        "cond_A": cond_A,
        "lambda_min_A": float(A_evals[0]),
        "lambda_max_A": float(A_evals[-1]),
        "solve_info": solve,
    }


def ifel_tr_stat_at_psi(theta_hat, X, y, x_star, psi, sigma, d_in, h1, h2,
                        variant="gauss_newton", ridge=1e-10, n_relin=1,
                        outer_mode="el_then_ael", inner_mode="el",
                        adjoint_solver="ridge", trunc_tau=1e-8,
                        activation=DEFAULT_ACTIVATION,
                        max_refit_iter=200, refit_grad_tol=1e-12):
    from optimizers import weighted_refit

    if inner_mode != "el":
        raise ValueError("Relinearization currently requires inner_mode='el'.")

    n = X.shape[0]
    base_w = torch.full((n,), 1.0 / n, dtype=theta_hat.dtype,
                        device=theta_hat.device)

    # Exactify stage-0: refit under uniform weights so that the baseline
    # solves the score equation to the same tolerance as the tilted refits.
    theta_base, stage0_info = weighted_refit(
        theta_hat, X, y, base_w, sigma, d_in, h1, h2,
        activation=activation, max_iter=max_refit_iter,
        grad_tol=refit_grad_tol, return_info=True)

    base = compute_ifel_pseudovalues_at_base(
        theta_base, base_w, X, y, x_star, sigma, d_in, h1, h2,
        variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
        trunc_tau=trunc_tau, activation=activation, center=True)
    base_v = base["v"].detach().cpu().numpy()
    base_res = _el_ratio_mean_1d_with_fallback(base_v, psi, mode=outer_mode)

    out = {
        "success": bool(base_res["success"]),
        "stat": float(base_res["stat"]) if base_res["success"] else np.inf,
        "psi": float(psi),
        "variant": variant,
        "n_relin_requested": int(n_relin),
        "n_relin_completed": 0,
        "base": {
            "psi_base": base["psi_base"],
            "weighted_score_norm": base["weighted_score_norm"],
            "phi_bar": base["phi_bar"],
            "stat_result": base_res,
        },
        "stages": [],
        "final": {
            "theta": theta_base,
            "base_w": base["base_w"],
            "pseudo": base,
            "stat_result": base_res,
        },
    }

    for stage_idx in range(1, int(n_relin) + 1):
        inner_res = el_ratio_mean_1d(base_v, psi, mode=inner_mode)
        if not inner_res["success"]:
            out["inner_failure_stage"] = stage_idx
            out["inner_failure_message"] = inner_res["message"]
            break

        stage_w = torch.as_tensor(
            inner_res["weights"][:n], dtype=theta_hat.dtype,
            device=theta_hat.device)
        stage_w = stage_w / torch.sum(stage_w)

        theta_next, refit_info = weighted_refit(
            theta_base, X, y, stage_w, sigma, d_in, h1, h2,
            activation=activation, max_iter=max_refit_iter,
            grad_tol=refit_grad_tol, return_info=True)

        pseudo_next = compute_ifel_pseudovalues_at_base(
            theta_next, stage_w, X, y, x_star, sigma, d_in, h1, h2,
            variant=variant, ridge=ridge, adjoint_solver=adjoint_solver,
            trunc_tau=trunc_tau, activation=activation, center=True)
        v_next = pseudo_next["v"].detach().cpu().numpy()
        outer_res = _el_ratio_mean_1d_with_fallback(
            v_next, psi, mode=outer_mode)
        psi_refit = float(net_output(
            theta_next, x_star, d_in, h1, h2, activation))

        stage = {
            "stage": stage_idx,
            "inner_result": inner_res,
            "outer_result": outer_res,
            "theta": theta_next,
            "base_w": stage_w,
            "pseudo": pseudo_next,
            "refit_info": refit_info,
            "theta_step_norm": float((theta_next - theta_base).norm()),
            "psi_refit": psi_refit,
            "profile_gap": psi_refit - float(psi),
            "max_weight": float(torch.max(stage_w)),
            "ess": float(1.0 / torch.sum(stage_w ** 2)),
        }
        out["stages"].append(stage)
        out["n_relin_completed"] = stage_idx
        out["success"] = bool(outer_res["success"])
        out["stat"] = float(outer_res["stat"]) if outer_res["success"] else np.inf
        out["final"] = {
            "theta": theta_next,
            "base_w": stage_w,
            "pseudo": pseudo_next,
            "stat_result": outer_res,
        }

        theta_base = theta_next
        base = pseudo_next
        base_v = v_next

    return out

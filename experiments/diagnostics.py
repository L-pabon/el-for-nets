"""Godambe sandwich covariance, geometry, spectral diagnostics, and plots."""
import math
import warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass
from matplotlib.widgets import Slider, CheckButtons
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import chi2

from ifel_core import (
    DEFAULT_ACTIVATION, HAS_TORCH_FUNC,
    make_spd, negloglik_i, negloglik_batch, net_output, batch_outputs,
    _hidden_states, unpack_theta, _psi_grad_hess,
    _score_matrix, _bread_matrix, _solve_ifel_adjoint,
)

if HAS_TORCH_FUNC:
    from torch.func import vmap, grad as func_grad, hessian as func_hessian


# ── Geometry ───────────────────────────────────────────────────────────

@dataclass
class Geometry:
    Sigma: torch.Tensor
    L: torch.Tensor
    ridge_used: float
    chol_retries: int = 0

    def apply_Sigma(self, v):
        return self.Sigma @ v

    def apply_M(self, v):
        if v.ndim == 1:
            return torch.cholesky_solve(v.unsqueeze(1), self.L).squeeze(1)
        return torch.cholesky_solve(v, self.L)

    def quad_Sigma(self, v):
        return float(v @ (self.Sigma @ v))

    def z_to_delta(self, z, cutoff):
        return math.sqrt(cutoff) * (self.L @ z)

    def grad_to_z(self, g):
        gz = self.L.T @ g
        nrm = torch.linalg.norm(gz)
        if nrm < 1e-30:
            gz = torch.randn_like(gz)
            nrm = torch.linalg.norm(gz)
        return gz / nrm


def _cholesky_with_retry(M, ridge, max_retries=6):
    ridge_cur = ridge
    for attempt in range(max_retries + 1):
        M_cur = make_spd(M, ridge=ridge_cur) if attempt > 0 else M
        try:
            L = torch.linalg.cholesky(M_cur)
            return L, ridge_cur, attempt
        except Exception:
            ridge_cur = max(ridge_cur * 10, 1e-14)
    M_cur = make_spd(M, ridge=ridge_cur)
    return torch.linalg.cholesky(M_cur), ridge_cur, max_retries + 1


def _geometry_from_sigma(Sigma, ridge):
    Sigma_sym = 0.5 * (Sigma + Sigma.T)
    try:
        LS = torch.linalg.cholesky(Sigma_sym)
        return Geometry(Sigma=Sigma_sym, L=LS, ridge_used=0.0, chol_retries=0)
    except Exception:
        Sigma_spd = make_spd(Sigma_sym, ridge=ridge)
        LS, r_s, ret_s = _cholesky_with_retry(Sigma_spd, ridge)
        return Geometry(Sigma=Sigma_spd, L=LS, ridge_used=r_s, chol_retries=ret_s)


def _as_geometry(Sigma_or_geom, ridge=1e-15):
    if isinstance(Sigma_or_geom, Geometry):
        return Sigma_or_geom
    if torch.is_tensor(Sigma_or_geom):
        return _geometry_from_sigma(Sigma_or_geom, ridge=ridge)
    raise TypeError("Expected Geometry or Sigma tensor")


# ── Bread/meat accumulation & Godambe assembly ────────────────────────

def _accumulate_bread_meat(theta_hat, X, y, sigma, d_in, h1, h2,
                           bread_mode="hessian",
                           activation=DEFAULT_ACTIVATION):
    n = X.shape[0]
    score_i = _score_matrix(theta_hat, X, y, sigma, d_in, h1, h2, activation)
    A_raw = (score_i.T @ score_i) / n

    variant = "score" if bread_mode == "hessian" else bread_mode
    B_raw = _bread_matrix(theta_hat, X, y, sigma, d_in, h1, h2,
                          variant, activation)
    return A_raw, B_raw


def _assemble_godambe(A_raw, B_raw, n, ridge, stabilize="sigma_first",
                      trunc_tau=None):
    info = {"chol_retries": 0, "ridge_used": ridge, "stabilize": stabilize}
    A = 0.5 * (A_raw + A_raw.T)
    B = 0.5 * (B_raw + B_raw.T)

    if stabilize == "baseline":
        A_use = make_spd(A, ridge=ridge)
        B_use = make_spd(B, ridge=ridge)
        B_inv = torch.linalg.pinv(B_use, rcond=ridge)
        Sigma = (B_inv @ A_use @ B_inv) / n
        Sigma = 0.5 * (Sigma + Sigma.T)
        geom = _geometry_from_sigma(Sigma, ridge=ridge)
        info["chol_retries"] = geom.chol_retries
        info["ridge_used"] = geom.ridge_used
        return A_use, B_use, geom, info

    if stabilize in ("cholesky", "sigma_first"):
        B_use = make_spd(B, ridge=ridge)
        LB, r_b, ret_b = _cholesky_with_retry(B_use, ridge)
        info["chol_retries"] = ret_b
        info["ridge_used"] = r_b
        A_use = make_spd(A, ridge=ridge) if stabilize == "cholesky" else A
        X_sol = torch.cholesky_solve(A_use, LB)
        Sigma = torch.cholesky_solve(X_sol.T, LB).T / n
        Sigma = 0.5 * (Sigma + Sigma.T)
        geom = _geometry_from_sigma(Sigma, ridge=ridge)
        info["chol_retries"] += geom.chol_retries
        info["ridge_used"] = max(info["ridge_used"], geom.ridge_used)
        return A_use, B_use, geom, info

    if stabilize == "truncated_svd":
        if trunc_tau is None:
            raise ValueError("trunc_tau must be provided for truncated_svd")
        evals, evecs = torch.linalg.eigh(B)
        threshold = trunc_tau ** 2 * float(evals.max())
        mask = evals >= threshold
        evals_inv = torch.where(mask, 1.0 / evals, torch.zeros_like(evals))
        B_pinv = evecs @ torch.diag(evals_inv) @ evecs.T
        Sigma = (B_pinv @ A @ B_pinv) / n
        Sigma = 0.5 * (Sigma + Sigma.T)
        info["trunc_tau"] = trunc_tau
        info["modes_kept"] = int(mask.sum())
        info["modes_total"] = int(evals.numel())
        geom = _geometry_from_sigma(Sigma, ridge=ridge)
        info["chol_retries"] = geom.chol_retries
        info["ridge_used"] = geom.ridge_used
        return A, B, geom, info

    raise ValueError(f"Unknown stabilize mode: {stabilize}")


def empirical_godambe(theta_hat, X, y, sigma, d_in, h1, h2,
                      ridge=1e-15, bread_mode="hessian",
                      activation=DEFAULT_ACTIVATION,
                      stabilize="sigma_first",
                      return_geometry=False, return_info=False):
    n = X.shape[0]
    A_raw, B_raw = _accumulate_bread_meat(
        theta_hat, X, y, sigma, d_in, h1, h2,
        bread_mode=bread_mode, activation=activation)

    A_hat, B_hat, geom, info = _assemble_godambe(
        A_raw, B_raw, n, ridge, stabilize=stabilize)

    if return_geometry:
        if return_info:
            return A_hat, B_hat, geom, info
        return A_hat, B_hat, geom

    Sigma_hat = geom.Sigma
    p = Sigma_hat.shape[0]
    I = torch.eye(p, dtype=Sigma_hat.dtype, device=Sigma_hat.device)
    M_G_hat = geom.apply_M(I)
    M_G_hat = 0.5 * (M_G_hat + M_G_hat.T)
    if return_info:
        return A_hat, B_hat, Sigma_hat, M_G_hat, info
    return A_hat, B_hat, Sigma_hat, M_G_hat


# ── Linearized / plugin CI ────────────────────────────────────────────

def _linearized_support_delta(g, Sigma, cutoff):
    v = Sigma @ g
    denom = float(g @ v)
    scale = math.sqrt(cutoff / max(denom, 1e-30))
    return scale * v


def output_ci_linearized(theta_hat, x_star, Sigma_hat, M_G_hat=None,
                         d_in=None, h1=None, h2=None,
                         activation=DEFAULT_ACTIVATION,
                         alpha=0.05, method="linearized", cache=None):
    if d_in is None or h1 is None or h2 is None:
        raise ValueError("d_in, h1, h2 must be provided")
    if M_G_hat is not None:
        warnings.warn(
            "M_G_hat is ignored; pass a Geometry object or Sigma tensor only.",
            DeprecationWarning, stacklevel=2)

    cutoff = float(chi2.ppf(1.0 - alpha, df=1))
    geom = _as_geometry(Sigma_hat)
    if cache is None:
        cache = {}

    psi_hat, grad_psi, _ = _psi_grad_hess(
        theta_hat, x_star, d_in, h1, h2, activation=activation, need_hess=False)

    var_from_sandwich = float(grad_psi @ geom.Sigma @ grad_psi)
    p = theta_hat.numel()
    I = torch.eye(p, dtype=theta_hat.dtype, device=theta_hat.device)
    M = geom.apply_M(I)
    var_from_godambe = float(grad_psi @ torch.linalg.solve(M, grad_psi))
    half_width = math.sqrt(cutoff * max(var_from_sandwich, 0.0))

    delta_plus = _linearized_support_delta(grad_psi, geom.Sigma, cutoff)
    delta_minus = -delta_plus

    if method == "linearized":
        ci = (float(psi_hat) - half_width, float(psi_hat) + half_width)

    elif method == "plugin":
        N = int(cache.get("plugin_n", 5000))
        z_samples = cache.get("z_samples")
        if (z_samples is None or z_samples.shape != (N, p)
                or z_samples.dtype != theta_hat.dtype
                or z_samples.device != theta_hat.device):
            z_samples = torch.randn(N, p, dtype=theta_hat.dtype,
                                    device=theta_hat.device)
            z_samples = z_samples / z_samples.norm(dim=1, keepdim=True)
            cache["z_samples"] = z_samples
        psi_vals = [float(psi_hat)]
        psi_vals.append(float(net_output(
            theta_hat + delta_plus, x_star, d_in, h1, h2, activation)))
        psi_vals.append(float(net_output(
            theta_hat + delta_minus, x_star, d_in, h1, h2, activation)))
        for i in range(N):
            delta_i = geom.z_to_delta(z_samples[i], cutoff)
            psi_vals.append(float(net_output(
                theta_hat + delta_i, x_star, d_in, h1, h2, activation)))
        ci = (min(psi_vals), max(psi_vals))

    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "psi_hat": float(psi_hat), "grad_psi": grad_psi,
        "var_from_sandwich": var_from_sandwich,
        "var_from_godambe": var_from_godambe,
        "half_width": half_width,
        "linearized_delta_plus": delta_plus,
        "linearized_delta_minus": delta_minus,
        "ci": ci,
    }


# ── Spectral diagnostics ──────────────────────────────────────────────

def stationarity_diagnostic(theta_hat, X, y, sigma, d_in, h1, h2,
                            activation=DEFAULT_ACTIVATION,
                            probe_eps=1e-3, verbose=True):
    """Diagnose whether theta_hat is near a local minimum of training loss."""
    def loss_fn(th):
        return negloglik_batch(th, X, y, sigma, d_in, h1, h2, activation)

    th = theta_hat.detach().clone().requires_grad_(True)
    loss_0 = float(loss_fn(th).detach())
    grad = torch.autograd.grad(loss_fn(th), th)[0].detach()
    grad_norm = float(torch.linalg.norm(grad))

    H = torch.autograd.functional.hessian(loss_fn, theta_hat).detach()
    H = 0.5 * (H + H.T)
    evals, evecs = torch.linalg.eigh(H)
    lam_min = float(evals.min())
    lam_max = float(evals.max())
    rel_neg_curv = abs(min(lam_min, 0.0)) / max(lam_max, 1e-30)

    v_min = evecs[:, 0]
    v_min = v_min / max(float(torch.linalg.norm(v_min)), 1e-30)
    loss_plus = float(loss_fn(theta_hat + probe_eps * v_min))
    loss_minus = float(loss_fn(theta_hat - probe_eps * v_min))
    loss_best = min(loss_plus, loss_minus)
    probe_improves = loss_best < (loss_0 - 1e-12 * max(abs(loss_0), 1.0))

    out = {
        "loss": loss_0,
        "grad_norm": grad_norm,
        "hessian_evals": evals,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "relative_negative_curvature": rel_neg_curv,
        "probe_eps": float(probe_eps),
        "loss_plus": loss_plus,
        "loss_minus": loss_minus,
        "probe_improves": bool(probe_improves),
    }

    if verbose:
        print()
        print("--- Stationarity diagnostic ---")
        print(f"  loss                  : {loss_0:.6e}")
        print(f"  ||grad||              : {grad_norm:.3e}")
        print(f"  lambda_min(H)         : {lam_min:.3e}")
        print(f"  lambda_max(H)         : {lam_max:.3e}")
        print(f"  rel_neg_curv          : {rel_neg_curv:.3e}")
        print(f"  loss(theta+eps*vmin)  : {loss_plus:.6e}")
        print(f"  loss(theta-eps*vmin)  : {loss_minus:.6e}")
        print(f"  probe indicates descent: {bool(probe_improves)}")
        print()

    return out


def spectral_diagnostics(theta_hat, X, y, sigma, d_in, h1, h2, geom,
                         ci_out, x_star, activation=DEFAULT_ACTIVATION,
                         bread_mode="gauss_newton"):
    n = X.shape[0]

    A_raw, B_raw = _accumulate_bread_meat(
        theta_hat, X, y, sigma, d_in, h1, h2,
        bread_mode=bread_mode, activation=activation)
    B_sym = 0.5 * (B_raw + B_raw.T)
    A_sym = 0.5 * (A_raw + A_raw.T)

    evals_B = torch.linalg.eigvalsh(B_sym)
    evals_A = torch.linalg.eigvalsh(A_sym)
    evals_Sigma = torch.linalg.eigvalsh(geom.Sigma)

    scale = n * sigma ** 2
    s_vals_J = torch.sqrt(scale * evals_B.clamp(min=0.0))
    s_min_J = float(s_vals_J.min())
    s_max_J = float(s_vals_J.max())
    cond_J = s_max_J / max(s_min_J, 1e-30)
    lam_min_B = float(evals_B.min())
    lam_max_B = float(evals_B.max())
    lam_min_A = float(evals_A.min())
    lam_max_A = float(evals_A.max())
    rel_neg_B = abs(min(lam_min_B, 0.0)) / max(lam_max_B, 1e-30)
    rel_neg_A = abs(min(lam_min_A, 0.0)) / max(lam_max_A, 1e-30)

    a1, z1, a2, z2 = _hidden_states(theta_hat, X, d_in, h1, h2, activation)
    sig_a2 = torch.sigmoid(a2)
    frac_linear = float((sig_a2 > 0.99).float().mean())
    frac_dead = float((sig_a2 < 0.01).float().mean())

    grad_psi = ci_out["grad_psi"]
    delta_plus = ci_out["linearized_delta_plus"]
    delta_minus = ci_out["linearized_delta_minus"]
    half_width = ci_out["half_width"]
    psi_hat = ci_out["psi_hat"]

    norm_delta = float(torch.linalg.norm(delta_plus))
    psi_plus = float(net_output(
        theta_hat + delta_plus, x_star, d_in, h1, h2, activation))
    psi_minus = float(net_output(
        theta_hat + delta_minus, x_star, d_in, h1, h2, activation))
    linear_plus = psi_hat + float(grad_psi @ delta_plus)
    linear_minus = psi_hat + float(grad_psi @ delta_minus)
    R_plus = psi_plus - linear_plus
    R_minus = psi_minus - linear_minus

    diag = {
        "s_min_J": s_min_J, "s_max_J": s_max_J, "cond_J": cond_J,
        "evals_B": evals_B, "evals_A": evals_A, "evals_Sigma": evals_Sigma,
        "lambda_min_B": lam_min_B, "lambda_max_B": lam_max_B,
        "lambda_min_A": lam_min_A, "lambda_max_A": lam_max_A,
        "relative_negative_curvature_B": rel_neg_B,
        "relative_negative_curvature_A": rel_neg_A,
        "frac_linear_L2": frac_linear, "frac_dead_L2": frac_dead,
        "norm_delta_plus": norm_delta, "half_width": half_width,
        "R_plus": R_plus, "R_minus": R_minus,
    }

    print()
    print("--- Spectral diagnostics ---")
    print()
    print(f"  s_min(J)              : {s_min_J:.3e}")
    print(f"  s_max(J)              : {s_max_J:.3e}")
    print(f"  cond(J) = s_max/s_min : {cond_J:.3e}")
    print(f"  rel_neg_curv(B)       : {rel_neg_B:.3e}")
    print(f"  rel_neg_curv(A)       : {rel_neg_A:.3e}")
    print()

    def _spec_str(evals, name):
        e = evals.detach().cpu().numpy()
        cond = e[-1] / max(abs(e[0]), 1e-30)
        bot, top = e[:3], e[-3:]
        return (f"  {name} bottom 3: {bot[0]:.2e}, {bot[1]:.2e}, {bot[2]:.2e}\n"
                f"  {name} top    3: {top[-3]:.2e}, {top[-2]:.2e}, {top[-1]:.2e}\n"
                f"  {name} cond   : {cond:.2e}")

    print(_spec_str(evals_B, "B (bread)"))
    print()
    print(_spec_str(evals_A, "A (meat) "))
    print()
    print(_spec_str(evals_Sigma, "Sigma    "))
    print()
    print(f"  Layer-2 softplus saturation:")
    print(f"    frac(linear) : {frac_linear:.3f}")
    print(f"    frac(dead)   : {frac_dead:.3f}")
    print()
    print(f"  ||delta_plus||        : {norm_delta:.3e}")
    print(f"  half_width (linear)   : {half_width:.3e}")
    print(f"  R_+ (remainder)       : {R_plus:+.3e}")
    print(f"  R_- (remainder)       : {R_minus:+.3e}")
    print(f"  |R_+| / half_width    : {abs(R_plus)/max(half_width,1e-30):.3f}")
    print(f"  |R_-| / half_width    : {abs(R_minus)/max(half_width,1e-30):.3f}")
    print()

    return diag


# ── Score-balance diagnostic ──────────────────────────────────────────

def score_balance_diagnostic(theta_hat, X, y, sigma, d_in, h1, h2,
                              query_points, variant="gauss_newton", ridge=1e-10,
                              adjoint_solver="ridge", trunc_tau=1e-8,
                              activation=DEFAULT_ACTIVATION, verbose=True):
    """Check whether optimization residual biases IFEL pseudo-values.

    For each query x, computes:
        phi_bar(x)  = -g_bar^T s_x      (score-balance bias on output)
        sigma_x     = std(phi_i)         (influence function spread)
        kappa_x     = |phi_bar| / (sigma_x / sqrt(n))

    kappa_x measures the bias in standard-error units.
    If kappa_x >> 0, centering is distorting the CI center.
    """
    n = X.shape[0]

    # Compute scores and bread once (shared across query points)
    g = _score_matrix(theta_hat, X, y, sigma, d_in, h1, h2, activation)
    g_bar = g.mean(dim=0)
    g_bar_norm = float(torch.linalg.norm(g_bar))
    A = _bread_matrix(theta_hat, X, y, sigma, d_in, h1, h2, variant, activation)

    results = []
    for x_star in query_points:
        psi_hat, r_x, _ = _psi_grad_hess(
            theta_hat, x_star, d_in, h1, h2, activation, need_hess=False)
        s_x, solve_info = _solve_ifel_adjoint(
            A, r_x, ridge=ridge, solver=adjoint_solver,
            trunc_tau=trunc_tau, return_info=True)

        phi = -(g @ s_x)
        phi_bar = float(phi.mean())
        phi_std = float(phi.std())
        se = phi_std / math.sqrt(n)
        kappa = abs(phi_bar) / max(se, 1e-30)

        results.append({
            "x": x_star,
            "psi_hat": float(psi_hat),
            "phi_bar": phi_bar,
            "phi_std": phi_std,
            "se": se,
            "kappa": kappa,
            "adjoint_solve_info": solve_info,
        })

    out = {
        "g_bar_norm": g_bar_norm, "n": n, "points": results,
        "variant": variant, "adjoint_solver": adjoint_solver,
        "trunc_tau": trunc_tau,
    }

    if verbose:
        print()
        print("--- Score-balance diagnostic ---")
        print(f"  variant               : {variant}")
        print(f"  adjoint solver        : {adjoint_solver}")
        print(f"  ||g_bar||             : {g_bar_norm:.3e}")
        print(f"  n                     : {n}")
        print()
        print(f"  {'x':>10s}  {'psi_hat':>9s}  {'phi_bar':>10s}  "
              f"{'se':>10s}  {'kappa':>8s}")
        print("  " + "-" * 58)
        for r in results:
            x_str = f"{float(r['x'][0]):+.2f}" if r['x'].numel() <= 2 else "..."
            print(f"  {x_str:>10s}  {r['psi_hat']:+9.5f}  "
                  f"{r['phi_bar']:+10.3e}  {r['se']:10.3e}  "
                  f"{r['kappa']:8.3f}")
        worst = max(results, key=lambda r: r["kappa"])
        print()
        print(f"  worst kappa           : {worst['kappa']:.3f} "
              f"(at x={float(worst['x'][0]):+.2f})")
        if worst["kappa"] > 0.5:
            print("  ** WARNING: kappa > 0.5 — score-balance bias is non-negligible")
            print("     Consider: center=False (one-step correction) or better optimizer")
        print()

    return out


# ── Plotting ───────────────────────────────────────────────────────────

def plot_3d_interactive(theta_true, theta_hat, Sigma_hat, M_G_hat,
                        X_train, y_train,
                        d_in, h1, h2, sigma,
                        sweep_range=(-5, 5), n_surface=100, n_x1=100, n_x2=20,
                        activation=DEFAULT_ACTIVATION, alpha=0.05):
    if d_in != 2:
        raise ValueError("plot_3d_interactive requires d_in=2.")
    geom = _as_geometry(Sigma_hat)
    ci_cache = {}

    x1_arr = np.linspace(sweep_range[0], sweep_range[1], n_x1)
    x2_vals = np.linspace(sweep_range[0], sweep_range[1], n_x2)

    ci_methods = [("Linearized", "C0"), ("Plugin", "C1")]

    from tqdm import tqdm
    slice_data = {}
    for x2_val in tqdm(x2_vals, desc="Precomputing slices"):
        y_true = np.empty(n_x1)
        y_pred = np.empty(n_x1)
        cis = {name: np.empty((n_x1, 2)) for name, _ in ci_methods}
        for k, v in enumerate(x1_arr):
            x = torch.tensor([v, x2_val])
            y_true[k] = float(net_output(theta_true, x, d_in, h1, h2, activation))
            res = output_ci_linearized(
                theta_hat, x, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, alpha=alpha, method="linearized",
                cache=ci_cache)
            cis["Linearized"][k] = res["ci"]
            y_pred[k] = res["psi_hat"]
            res_plug = output_ci_linearized(
                theta_hat, x, geom, d_in=d_in, h1=h1, h2=h2,
                activation=activation, alpha=alpha, method="plugin",
                cache=ci_cache)
            cis["Plugin"][k] = res_plug["ci"]
        slice_data[x2_val] = (y_true, y_pred, cis)

    g1 = np.linspace(sweep_range[0], sweep_range[1], n_surface)
    g2 = np.linspace(sweep_range[0], sweep_range[1], n_surface)
    X1, X2 = np.meshgrid(g1, g2)
    Z_pred = np.empty_like(X1)
    for i in range(n_surface):
        for j in range(n_surface):
            x = torch.tensor([X1[i, j], X2[i, j]])
            Z_pred[i, j] = float(net_output(theta_hat, x, d_in, h1, h2, activation))

    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)
    fig.subplots_adjust(bottom=0.15)

    Z_true = np.empty_like(X1)
    for i in range(n_surface):
        for j in range(n_surface):
            x = torch.tensor([X1[i, j], X2[i, j]])
            Z_true[i, j] = float(net_output(theta_true, x, d_in, h1, h2, activation))
    ax.plot_surface(X1, X2, Z_true, alpha=0.25, color="red", edgecolor="none")
    ax.scatter(X_train[:, 0].numpy(), X_train[:, 1].numpy(), y_train.numpy(),
               s=14, alpha=0.5, color="gray", depthshade=True, label="Training data")
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    ax.set_title("Predicted surface with interactive CI slice")

    visible = {name: (name == "Linearized") for name, _ in ci_methods}
    slice_artists_3d = []
    current_x2 = [0.0]

    def draw_slice(x2_val):
        idx = int(np.argmin(np.abs(x2_vals - x2_val)))
        x2_snap = x2_vals[idx]
        current_x2[0] = x2_snap
        y_true, y_pred, cis = slice_data[x2_snap]

        for a in slice_artists_3d:
            a.remove()
        slice_artists_3d.clear()

        x2_arr = np.full_like(x1_arr, x2_snap)
        line_pred, = ax.plot(x1_arr, x2_arr, y_pred, "C0-", linewidth=2)
        slice_artists_3d.append(line_pred)
        line_true, = ax.plot(x1_arr, x2_arr, y_true, "r-", linewidth=2)
        slice_artists_3d.append(line_true)

        ci_lin = cis["Linearized"]
        bottom = list(zip(x1_arr, x2_arr, ci_lin[:, 0]))
        top = list(zip(x1_arr[::-1], x2_arr[::-1], ci_lin[::-1, 1]))
        poly = Poly3DCollection([bottom + top], alpha=0.3, facecolor="C0",
                                edgecolor="none")
        ax.add_collection3d(poly)
        slice_artists_3d.append(poly)

        ax2.clear()
        for name, color in ci_methods:
            if visible[name]:
                ci = cis[name]
                ax2.fill_between(x1_arr, ci[:, 0], ci[:, 1],
                                 alpha=0.18, color=color, label=name)
        ax2.plot(x1_arr, y_true, "r-", linewidth=2, label="True f(x)")
        ax2.plot(x1_arr, y_pred, "C0--", linewidth=2, label="Predicted f(x)")
        ax2.scatter(X_train[:, 0].numpy(), y_train.numpy(), s=12, alpha=0.25,
                    color="gray", label="Training data")
        ax2.set_xlabel("x1"); ax2.set_ylabel("y")
        ax2.set_title(f"CI comparison  (x2 = {x2_snap:.2f})")
        ax2.legend(fontsize=8)
        fig.canvas.draw_idle()

    draw_slice(0.0)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="C0", lw=0, marker="s", markersize=10,
               alpha=0.25, label="Predicted surface"),
        Line2D([0], [0], color="gray", lw=0, marker="o", markersize=5,
               alpha=0.5, label="Training data"),
        Line2D([0], [0], color="C0", lw=2, label="Predicted (slice)"),
        Line2D([0], [0], color="r", lw=2, label="True (slice)"),
        Line2D([0], [0], color="C0", lw=8, alpha=0.3, label="Linearized CI"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    labels = [name for name, _ in ci_methods]
    init_states = [visible[name] for name in labels]
    ax_check = fig.add_axes([0.01, 0.35, 0.10, 0.22])
    check = CheckButtons(ax_check, labels, init_states)
    for lbl_text, (_, color) in zip(check.labels, ci_methods):
        lbl_text.set_color(color)
        lbl_text.set_fontsize(8)

    def on_check(label):
        visible[label] = not visible[label]
        draw_slice(current_x2[0])

    check.on_clicked(on_check)
    fig._check = check

    ax_slider = fig.add_axes([0.20, 0.04, 0.60, 0.03])
    slider = Slider(ax_slider, "x2 slice", sweep_range[0], sweep_range[1],
                    valinit=0.0, valstep=x2_vals)
    slider.on_changed(draw_slice)
    fig._slider = slider

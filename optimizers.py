"""Fitting routines for teacher and student networks."""
import warnings
import torch
from torch import optim

from ifel_core import (
    n_params, batch_outputs, negloglik_batch, negloglik_weighted, make_spd,
    DEFAULT_ACTIVATION,
)


def _newton_polish(theta_init, loss_fn, grad_tol=1e-10, max_iter=200,
                   damping_min=1e-6):
    """Polish parameters via modified Newton with backtracking line search.

    For small p (e.g. 13) we compute the full Hessian each iteration.
    Eigenvalues are clamped to at least damping_min to handle near-singular
    or slightly indefinite Hessians (common near neural net symmetries).

    Returns (theta_polished, info_dict).
    """
    theta = theta_init.detach().clone()
    p = theta.numel()

    for it in range(max_iter):
        # Gradient
        th = theta.clone().requires_grad_(True)
        loss = loss_fn(th)
        grad = torch.autograd.grad(loss, th)[0].detach()
        grad_norm = float(grad.norm())
        cur_loss = float(loss.detach())

        if grad_norm < grad_tol:
            return theta, {
                "grad_norm": grad_norm, "loss": cur_loss,
                "n_iter": it, "converged": True,
            }

        # Hessian with absolute eigenvalue modification:
        # |lambda_i| preserves curvature scale while ensuring descent.
        H = torch.autograd.functional.hessian(loss_fn, theta).detach()
        H = 0.5 * (H + H.T)
        evals, evecs = torch.linalg.eigh(H)
        evals_mod = torch.clamp(evals.abs(), min=damping_min)
        H_mod = evecs @ torch.diag(evals_mod) @ evecs.T

        # Newton direction: H_mod @ delta = grad
        delta = torch.linalg.solve(H_mod, grad)
        slope = float(grad @ delta)

        # Backtracking line search (Armijo)
        alpha = 1.0
        for _ in range(40):
            candidate = theta - alpha * delta
            new_loss = float(loss_fn(candidate))
            if new_loss <= cur_loss - 1e-4 * alpha * slope:
                break
            alpha *= 0.5

        theta = (theta - alpha * delta).detach()

    # Did not converge within max_iter
    th = theta.clone().requires_grad_(True)
    loss = loss_fn(th)
    grad = torch.autograd.grad(loss, th)[0].detach()
    return theta, {
        "grad_norm": float(grad.norm()), "loss": float(loss.detach()),
        "n_iter": max_iter, "converged": float(grad.norm()) < grad_tol,
    }


def _teacher_target(X):
    return torch.sin(X.mean(dim=-1))


def fit_teacher(d_in, h1, h2, seed=0, n_restarts=3,
                activation=DEFAULT_ACTIVATION,
                input_dist="uniform_box", input_box=5.0):
    from simulation import sample_inputs

    gen0 = torch.Generator().manual_seed(seed)
    probe_X = sample_inputs(
        n=512, d_in=d_in, gen=gen0,
        input_dist=input_dist, input_box=input_box,
        exclude_band=False)
    y_target = _teacher_target(probe_X)

    p = n_params(d_in, h1, h2)
    best_theta, best_loss = None, float('inf')

    for r in range(n_restarts):
        gen = torch.Generator().manual_seed(seed + r + 1)
        theta = (0.2 * torch.randn(p, generator=gen)).requires_grad_(True)
        optimizer = optim.Adam([theta], lr=0.02)
        for _ in range(5000):
            optimizer.zero_grad()
            preds = batch_outputs(theta, probe_X, d_in, h1, h2,
                                  activation=activation)
            loss = torch.mean((preds - y_target) ** 2)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final = float(torch.mean(
                (batch_outputs(theta, probe_X, d_in, h1, h2,
                               activation=activation) - y_target) ** 2))
        if final < best_loss:
            best_loss = final
            best_theta = theta.detach().clone()

    if best_loss > 0.05:
        raise RuntimeError(
            f"fit_teacher failed: best MSE = {best_loss:.4e} > 0.05")
    return best_theta


def _lbfgs_polish(theta_init, loss_fn, adam_steps=10000, adam_lr=1e-4,
                   max_iter=1000, tolerance_grad=1e-12):
    """Polish parameters via Adam fine-tuning + L-BFGS.

    Adam at a small learning rate smooths the path toward the minimum;
    L-BFGS then drives ||grad|| to near zero with superlinear convergence.
    """
    # Adam fine-tuning: gently nudge into a good basin
    theta = theta_init.detach().clone().requires_grad_(True)
    adam = optim.Adam([theta], lr=adam_lr)
    for _ in range(adam_steps):
        adam.zero_grad()
        loss = loss_fn(theta)
        loss.backward()
        adam.step()

    # L-BFGS: drive gradient to near zero
    theta = theta.detach().clone().requires_grad_(True)
    lbfgs = optim.LBFGS([theta], max_iter=max_iter,
                         line_search_fn="strong_wolfe",
                         tolerance_grad=tolerance_grad)

    def closure():
        lbfgs.zero_grad()
        loss = loss_fn(theta)
        loss.backward()
        return loss

    lbfgs.step(closure)

    with torch.no_grad():
        final_loss = float(loss_fn(theta))
    th = theta.detach().clone().requires_grad_(True)
    grad = torch.autograd.grad(loss_fn(th), th)[0].detach()
    grad_norm = float(grad.norm())

    return theta.detach(), {
        "grad_norm": grad_norm, "loss": final_loss,
        "converged": grad_norm < tolerance_grad,
    }


def fit_student(X, y, sigma, d_in, h1, h2, seed=0, n_restarts=1,
                activation=DEFAULT_ACTIVATION, grad_tol=1e-10,
                return_info=False):
    p = n_params(d_in, h1, h2)
    best_theta, best_loss, best_info = None, float('inf'), None

    def student_loss(th):
        return negloglik_batch(th, X, y, sigma, d_in, h1, h2,
                               activation=activation)

    for r in range(n_restarts):
        gen = torch.Generator().manual_seed(seed + r)
        theta = (0.2 * torch.randn(p, generator=gen)).requires_grad_(True)
        optimizer = optim.Adam([theta], lr=0.02)
        for _ in range(5000):
            optimizer.zero_grad()
            loss = student_loss(theta)
            loss.backward()
            optimizer.step()

        # Newton polish (may not fully converge)
        theta_polished, polish_info = _newton_polish(
            theta, student_loss, grad_tol=grad_tol)

        # L-BFGS polish: reliably drives ||grad|| to near zero
        theta_polished, lbfgs_info = _lbfgs_polish(
            theta_polished, student_loss)
        polish_info.update(lbfgs_info)

        if polish_info["loss"] < best_loss:
            best_loss = polish_info["loss"]
            best_theta = theta_polished
            best_info = polish_info

    if return_info:
        return best_theta, best_info
    return best_theta


def weighted_refit(theta_init, X, y, w, sigma, d_in, h1, h2,
                   activation=DEFAULT_ACTIVATION, max_iter=200,
                   grad_tol=1e-12, adam_steps=0, adam_lr=1e-4,
                   return_info=False):
    w = torch.as_tensor(w, dtype=theta_init.dtype, device=theta_init.device)
    w = w.reshape(-1)
    sw = torch.sum(w)
    if float(sw) <= 0.0:
        raise RuntimeError("Non-positive total weight in weighted refit.")
    w = w / sw

    def weighted_loss(th):
        return negloglik_weighted(
            th, X, y, w, sigma, d_in, h1, h2, activation=activation)

    theta_refit, info = _lbfgs_polish(
        theta_init, weighted_loss, adam_steps=adam_steps, adam_lr=adam_lr,
        max_iter=max_iter, tolerance_grad=grad_tol)
    info = dict(info)
    info["max_weight"] = float(torch.max(w))
    info["ess"] = float(1.0 / torch.sum(w ** 2))

    if return_info:
        return theta_refit, info
    return theta_refit


def weighted_refit_local(theta_hat, weights, X, y, sigma, d_in, h1, h2,
                         A_prox, kappa=10.0, n_steps=300, lr=0.03,
                         activation=DEFAULT_ACTIVATION):
    w = torch.as_tensor(weights, dtype=theta_hat.dtype,
                        device=theta_hat.device).reshape(-1)
    w = torch.clamp(w, min=0.0)
    sw = torch.sum(w)
    if float(sw) <= 0.0:
        raise RuntimeError("Non-positive total weight in weighted refit.")
    w = w / sw

    theta = theta_hat.detach().clone().requires_grad_(True)
    A_reg = make_spd(0.5 * (A_prox + A_prox.T), ridge=1e-10)
    opt = optim.Adam([theta], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        preds = batch_outputs(theta, X, d_in, h1, h2, activation=activation)
        data_loss = 0.5 * torch.sum(w * (y - preds).pow(2)) / (sigma ** 2)
        delta = theta - theta_hat
        prox = 0.5 * kappa * (delta @ (A_reg @ delta))
        loss = data_loss + prox
        loss.backward()
        opt.step()
    return theta.detach()

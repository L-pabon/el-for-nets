"""Plot CI bands for all ablation configs (variant x ridge x alpha).

Single seed, no MC.  Shows how CI width varies spatially.
Uses exclude_band to create a data gap where uncertainty should grow.
Interactive CheckButtons to toggle each config on/off.

Usage:  python plot_ci_bands.py
"""
import math
import itertools
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons
from tqdm import tqdm

from simulation import generate_data, axis_point, DemoConfig
from optimizers import fit_teacher, fit_student
from ifel_core import (
    DEFAULT_ACTIVATION, n_params, net_output, batch_outputs, ifel_ci,
)

torch.set_default_dtype(torch.double)

# ── Ablation grid (matches ablation_focused.py) ─────────────────────
VARIANTS = ["gauss_newton", "score"]
RIDGES = [1e-8, 1e-10]
ALPHAS = [0.05, 0.40]

CONFIGS = list(itertools.product(VARIANTS, RIDGES, ALPHAS))
_V = {"gauss_newton": "GN", "score": "SC"}
CONFIG_NAMES = [
    f"{_V[v]}_r{-int(math.log10(r))}_a{int(100*(1-a))}"
    for v, r, a in CONFIGS
]

# ── Color palette: one color per (variant, ridge) ───────────────────
_COLORS = {
    ("gauss_newton", 1e-8):  "#1f77b4",  # blue
    ("gauss_newton", 1e-10): "#2ca02c",  # green
    ("score", 1e-8):         "#ff7f0e",  # orange
    ("score", 1e-10):        "#d62728",  # red
}


def main():
    seed = 123
    d_in, h1, h2, sigma = 1, 2, 2, 0.40
    n = 120
    input_box = 5.0

    # ── Fit teacher & generate data WITH a gap ───────────────────────
    theta_true = fit_teacher(d_in, h1, h2)

    # Gap band: exclude data from [1.0, 2.0] so CI should widen there
    band = (1.0, 2.0)
    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n, sigma=sigma, input_box=input_box,
        exclude_band=True, band=band)

    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + 1)

    # ── Dense x grid ─────────────────────────────────────────────────
    n_plot = 200
    x_plot = torch.linspace(-input_box, input_box, n_plot).unsqueeze(1)
    x_np = x_plot[:, 0].numpy()
    y_true = batch_outputs(theta_true, x_plot, d_in, h1, h2).detach().numpy()
    y_hat = batch_outputs(theta_hat, x_plot, d_in, h1, h2).detach().numpy()

    # ── Compute CI bands for all configs ─────────────────────────────
    bands = {}  # config_idx -> (lo_array, hi_array)
    for ci_idx, (variant, ridge, alpha) in enumerate(tqdm(CONFIGS, desc="configs")):
        lo = np.full(n_plot, np.nan)
        hi = np.full(n_plot, np.nan)
        for i in range(n_plot):
            try:
                res = ifel_ci(
                    theta_hat, X, y, x_plot[i], sigma, d_in, h1, h2,
                    alpha=alpha, variant=variant, ridge=ridge,
                    adjoint_solver="ridge",
                    el_mode="el_then_ael", center=False)
                lo_v, hi_v = res["ci"]
                if np.isfinite(lo_v) and np.isfinite(hi_v):
                    lo[i], hi[i] = lo_v, hi_v
            except Exception:
                pass
        bands[ci_idx] = (lo, hi)

    # ── Plot: two panels (alpha=0.05 top, alpha=0.40 bottom) ────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Track artists per panel for toggling
    # Key: (ax_idx, config_label) -> list of artists (fill + 2 edge lines)
    artists = {}  # label -> list of artists across both panels
    panel_artists = [{}, {}]  # per-panel: label -> list of artists

    for ax_idx, alpha in enumerate(ALPHAS):
        ax = axes[ax_idx]
        nominal = 1.0 - alpha

        # Training data
        ax.scatter(X[:, 0].numpy(), y.numpy(), s=10, alpha=0.3,
                   color="gray", zorder=1)
        # True & fitted curves
        ax.plot(x_np, y_true, "r-", lw=2, label="true f(x)", zorder=5)
        ax.plot(x_np, y_hat, "k--", lw=1.5, label="fit f(x)", zorder=5)

        # Shade the data gap
        ax.axvspan(band[0], band[1], color="yellow", alpha=0.12,
                   label="data gap")

        # CI bands for this alpha
        for ci_idx, (variant, ridge, a) in enumerate(CONFIGS):
            if a != alpha:
                continue
            lo, hi = bands[ci_idx]
            color = _COLORS[(variant, ridge)]
            label = f"{_V[variant]}_r{-int(math.log10(ridge))}"

            fill = ax.fill_between(x_np, lo, hi,
                                   color=color, alpha=0.12, zorder=2)
            line_lo, = ax.plot(x_np, lo, color=color, lw=0.8, alpha=0.6,
                               zorder=3)
            line_hi, = ax.plot(x_np, hi, color=color, lw=0.8, alpha=0.6,
                               zorder=3)

            panel_artists[ax_idx][label] = [fill, line_lo, line_hi]
            if label not in artists:
                artists[label] = []
            artists[label].extend([fill, line_lo, line_hi])

        ax.set_ylabel("y")
        ax.set_title(f"IFEL CI bands  —  alpha={alpha}, nominal={nominal:.0%}  "
                     f"(n={n}, data gap [{band[0]}, {band[1]}])")

    axes[1].set_xlabel("x")

    # ── Dynamic y-limits ─────────────────────────────────────────────
    def _update_ylim():
        for ax_idx, alpha in enumerate(ALPHAS):
            ax = axes[ax_idx]
            ymin = min(y_true.min(), y_hat.min())
            ymax = max(y_true.max(), y_hat.max())
            for label, art_list in panel_artists[ax_idx].items():
                fill = art_list[0]
                if fill.get_visible():
                    ci_idx_list = [ci for ci, (v, r, a) in enumerate(CONFIGS)
                                   if a == alpha and
                                   f"{_V[v]}_r{-int(math.log10(r))}" == label]
                    for ci in ci_idx_list:
                        lo, hi = bands[ci]
                        lo_f = lo[np.isfinite(lo)]
                        hi_f = hi[np.isfinite(hi)]
                        if len(lo_f): ymin = min(ymin, lo_f.min())
                        if len(hi_f): ymax = max(ymax, hi_f.max())
            pad = 0.08 * (ymax - ymin) if ymax > ymin else 0.1
            ax.set_ylim(ymin - pad, ymax + pad)

    _update_ylim()

    # ── CheckButtons sidebar ─────────────────────────────────────────
    plt.subplots_adjust(left=0.20)
    config_labels = sorted(artists.keys())
    label_colors = []
    for lbl in config_labels:
        # Parse variant and ridge from label
        for (v, r), c in _COLORS.items():
            if lbl == f"{_V[v]}_r{-int(math.log10(r))}":
                label_colors.append(c)
                break

    rax = plt.axes([0.01, 0.25, 0.16, 0.50])
    rax.set_frame_on(False)
    check = CheckButtons(rax, config_labels, [True] * len(config_labels))

    # Color the labels
    for lbl_text, color in zip(check.labels, label_colors):
        lbl_text.set_color(color)
        lbl_text.set_fontsize(9)

    def toggle(label):
        for art in artists[label]:
            art.set_visible(not art.get_visible())
        _update_ylim()
        fig.canvas.draw_idle()

    check.on_clicked(toggle)

    plt.savefig("ci_bands_ablation.png", dpi=150, bbox_inches="tight")
    print("Saved ci_bands_ablation.png")
    plt.show()


if __name__ == "__main__":
    main()

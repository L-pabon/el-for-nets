"""Coverage comparison: centered vs uncorrected IFEL pseudo-values.

Parallelized across cores.
"""
import math, numpy as np, torch, multiprocessing as mp
from simulation import generate_data, axis_point
from optimizers import fit_teacher, fit_student
from ifel_core import DEFAULT_ACTIVATION, net_output, ifel_ci


def _trial_worker(task):
    seed = task["seed"]
    M = task["M"]
    n_val = task["n"]
    d_in, h1, h2, sigma, alpha = task["d_in"], task["h1"], task["h2"], task["sigma"], task["alpha"]
    theta_true = torch.as_tensor(task["theta_true"])
    test_x1 = task["test_x1"]
    test_pts = [axis_point(v, d_in=d_in) for v in test_x1]

    X, y = generate_data(
        theta_true, seed=seed, d_in=d_in, h1=h1, h2=h2,
        n=n_val, sigma=sigma)
    theta_hat = fit_student(X, y, sigma, d_in, h1, h2, seed=seed + M)

    covered_c = np.zeros(len(test_pts), dtype=int)
    covered_u = np.zeros(len(test_pts), dtype=int)

    for j, x_star in enumerate(test_pts):
        psi_true = float(net_output(theta_true, x_star, d_in, h1, h2))

        res_c = ifel_ci(theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                        alpha=alpha, variant="score",
                        adjoint_solver="ridge", el_mode="el_then_ael",
                        center=True)
        lo, hi = res_c["ci"]
        if lo <= psi_true <= hi:
            covered_c[j] = 1

        res_u = ifel_ci(theta_hat, X, y, x_star, sigma, d_in, h1, h2,
                        alpha=alpha, variant="score",
                        adjoint_solver="ridge", el_mode="el_then_ael",
                        center=False)
        lo, hi = res_u["ci"]
        if lo <= psi_true <= hi:
            covered_u[j] = 1

    return {"covered_c": covered_c, "covered_u": covered_u}


def main():
    d_in, h1, h2, sigma, alpha = 1, 2, 2, 0.40, 0.05
    nominal = 1.0 - alpha
    test_x1 = [-2.0, 0.0, 2.0]
    M = 200

    theta_true = fit_teacher(d_in, h1, h2)
    theta_true_np = theta_true.detach().cpu().numpy().tolist()

    for n_val in [120, 500]:
        print(f"\n{'='*60}")
        print(f"n = {n_val}, M = {M}")
        print(f"{'='*60}")

        tasks = []
        for m in range(M):
            tasks.append({
                "seed": m, "M": M, "n": n_val,
                "d_in": d_in, "h1": h1, "h2": h2,
                "sigma": sigma, "alpha": alpha,
                "theta_true": theta_true_np,
                "test_x1": test_x1,
            })

        covered_c = np.zeros(len(test_x1), dtype=int)
        covered_u = np.zeros(len(test_x1), dtype=int)

        ctx = mp.get_context("spawn")
        n_workers = min(16, mp.cpu_count())
        with ctx.Pool(processes=n_workers) as pool:
            from tqdm import tqdm
            for out in tqdm(pool.imap_unordered(_trial_worker, tasks, chunksize=2),
                            total=M, desc=f"n={n_val}"):
                covered_c += out["covered_c"]
                covered_u += out["covered_u"]

        print(f"\n  Nominal: {nominal:.2f}")
        print(f"  {'x':>6s}  {'centered':>10s}  {'uncorrected':>12s}")
        print(f"  {'-'*36}")
        for j, v in enumerate(test_x1):
            c_c = covered_c[j] / M
            c_u = covered_u[j] / M
            se_c = math.sqrt(c_c * (1 - c_c) / M)
            se_u = math.sqrt(c_u * (1 - c_u) / M)
            print(f"  {v:+6.1f}  {c_c:.3f}±{se_c:.3f}  {c_u:.3f}±{se_u:.3f}")

        avg_c = covered_c.mean() / M
        avg_u = covered_u.mean() / M
        print(f"  {'avg':>6s}  {avg_c:.3f}         {avg_u:.3f}")


if __name__ == "__main__":
    main()

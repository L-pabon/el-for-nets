"""TR diagnostic: stage-by-stage profile gap + exact profile EL benchmark.

Part 1 (stages): Tracks profile gap, weighted score norm, EL stat, and
    theta step across TR stages 0/1/2 to see whether relinearization
    collapses the profile gap.

Part 2 (profile): Computes exact profile EL stat at psi_true on a small
    number of seeds and compares to IFEL.  If exact profile EL is near
    nominal while IFEL is not, linearization is confirmed as the bottleneck.

Usage:
  python tr_diagnostic.py                    # run both
  python tr_diagnostic.py stages             # Part 1 only
  python tr_diagnostic.py profile            # Part 2 only
  python tr_diagnostic.py both 200 30 8      # M1=200 M2=30 n_jobs=8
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
    compute_ifel_pseudovalues, el_ratio_mean_1d,
    ifel_tr_stat_at_psi, net_output,
)
from numerical_el import profile_el_at_psi_reparam

torch.set_default_dtype(torch.double)

TEST_X1 = [-2.0, -0.5, 1.5, 2.5]
D_IN, H1, H2, SIGMA = 1, 2, 2, 0.40
RIDGE = 1e-10
CHI2_95 = float(chi2.ppf(0.95, df=1))


# ═══════════════════════════════════════════════════════════════════════
#  Part 1: Stage-by-stage TR diagnostics
# ═══════════════════════════════════════════════════════════════════════

def _stage_worker(task):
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

        for variant in ["score", "gauss_newton"]:
            try:
                out = ifel_tr_stat_at_psi(
                    theta_hat, X, y, x_star, psi_true, SIGMA,
                    D_IN, H1, H2,
                    variant=variant, ridge=RIDGE, n_relin=2,
                    outer_mode="el", inner_mode="el",
                    adjoint_solver="ridge",
                    max_refit_iter=200, refit_grad_tol=1e-12)

                # Stage 0 (base)
                base = out["base"]
                base_stat_res = base["stat_result"]
                stat0 = float(base_stat_res["stat"]) if base_stat_res["success"] else np.nan
                gap0 = base["psi_base"] - psi_true
                snorm0 = base["weighted_score_norm"]

                profile_gaps = [gap0]
                score_norms = [snorm0]
                stats = [stat0]
                theta_steps = [0.0]
                max_weights = [1.0 / n_val]
                ess_vals = [float(n_val)]

                # Stages 1, 2
                for stage in out["stages"]:
                    profile_gaps.append(stage["profile_gap"])
                    score_norms.append(stage["pseudo"]["weighted_score_norm"])
                    s_res = stage["outer_result"]
                    stats.append(float(s_res["stat"]) if s_res["success"] else np.nan)
                    theta_steps.append(stage["theta_step_norm"])
                    max_weights.append(stage["max_weight"])
                    ess_vals.append(stage["ess"])

                results.append({
                    "seed": seed,
                    "n": n_val,
                    "x_val": TEST_X1[j],
                    "variant": variant,
                    "base_grad_norm": base_grad_norm,
                    "psi_true": psi_true,
                    "n_stages_completed": out["n_relin_completed"],
                    "profile_gap": profile_gaps,
                    "score_norm": score_norms,
                    "stat": stats,
                    "theta_step": theta_steps,
                    "max_weight": max_weights,
                    "ess": ess_vals,
                })
            except Exception:
                continue

    return results


def run_stage_diagnostics(M=200, n_jobs=8, n_vals=(200, 500)):
    theta_true = fit_teacher(D_IN, H1, H2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    for n_val in n_vals:
        print(f"\n{'='*80}")
        print(f"  Stage diagnostics: n={n_val}, M={M}")
        print(f"{'='*80}")

        tasks = [{"seed": m, "M": M, "n": n_val,
                  "theta_true": theta_true_list}
                 for m in range(M)]

        all_results = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for out in tqdm(
                    pool.imap_unordered(_stage_worker, tasks, chunksize=2),
                    total=M, desc=f"n={n_val}"):
                all_results.extend(out)

        # Collect base grad norms (one per trial)
        grad_norms = []
        seen_seeds = set()
        for r in all_results:
            if r["seed"] not in seen_seeds:
                seen_seeds.add(r["seed"])
                grad_norms.append(r["base_grad_norm"])
        grad_norms = np.array(grad_norms)
        print(f"\n  Base fit quality: mean_grad_norm={np.mean(grad_norms):.4e}, "
              f"frac(>1e-6)={np.mean(grad_norms > 1e-6):.3f}, "
              f"max={np.max(grad_norms):.4e}")

        for vname in ["score", "gauss_newton"]:
            vlabel = "score" if vname == "score" else "GN"
            print(f"\n--- {vlabel} variant ---")
            hdr = (f"{'x':>6s} | {'stage':>5s} | {'n_ok':>5s} | "
                   f"{'mean|gap|':>10s} | {'med|gap|':>10s} | "
                   f"{'mean snorm':>10s} | {'mean stat':>10s} | "
                   f"{'med stat':>10s} | {'cov95':>6s} | "
                   f"{'mean step':>10s} | {'mean maxw':>10s} | "
                   f"{'mean ess':>8s} | {'mean dstat':>10s}")
            print(hdr)
            print("-" * len(hdr))

            for x_val in TEST_X1:
                rows = [r for r in all_results
                        if r["variant"] == vname and r["x_val"] == x_val]
                if not rows:
                    continue

                # Determine max stages available
                max_stages = max(len(r["stat"]) for r in rows)

                for s in range(max_stages):
                    gaps = []
                    snorms = []
                    st = []
                    steps = []
                    maxws = []
                    ess = []
                    dstats = []

                    for r in rows:
                        if s < len(r["stat"]):
                            sv = r["stat"][s]
                            gv = r["profile_gap"][s]
                            if np.isfinite(sv):
                                gaps.append(abs(gv))
                                snorms.append(r["score_norm"][s])
                                st.append(sv)
                                steps.append(r["theta_step"][s])
                                maxws.append(r["max_weight"][s])
                                ess.append(r["ess"][s])
                                s0 = r["stat"][0]
                                dstats.append(sv - s0 if np.isfinite(s0) else np.nan)

                    if not st:
                        continue

                    gaps = np.array(gaps)
                    snorms = np.array(snorms)
                    st = np.array(st)
                    steps = np.array(steps)
                    maxws = np.array(maxws)
                    ess_arr = np.array(ess)
                    dstats = np.array([d for d in dstats if np.isfinite(d)])

                    cov95 = np.mean(st <= CHI2_95)

                    print(f"{x_val:>+6.1f} | {s:>5d} | {len(st):>5d} | "
                          f"{np.mean(gaps):>10.4e} | {np.median(gaps):>10.4e} | "
                          f"{np.mean(snorms):>10.4e} | {np.mean(st):>10.4f} | "
                          f"{np.median(st):>10.4f} | {cov95:>5.1%} | "
                          f"{np.mean(steps):>10.4e} | {np.mean(maxws):>10.4e} | "
                          f"{np.mean(ess_arr):>8.1f} | "
                          f"{np.mean(dstats):>+10.4f}" if len(dstats) > 0
                          else f"{x_val:>+6.1f} | {s:>5d} | {len(st):>5d} | -- |")

            # Per-stage coverage summary across all x_vals
            rows_all = [r for r in all_results if r["variant"] == vname]
            if rows_all:
                max_stages = max(len(r["stat"]) for r in rows_all)
                print(f"\n  Coverage summary (avg over x_vals):")
                for s in range(max_stages):
                    vals = [r["stat"][s] for r in rows_all
                            if s < len(r["stat"]) and np.isfinite(r["stat"][s])]
                    if vals:
                        vals = np.array(vals)
                        print(f"    stage {s}: cov95={np.mean(vals <= CHI2_95):.1%}, "
                              f"mean_stat={np.mean(vals):.4f}, "
                              f"med_stat={np.median(vals):.4f}, "
                              f"n={len(vals)}")


# ═══════════════════════════════════════════════════════════════════════
#  Part 2: Exact profile EL benchmark
# ═══════════════════════════════════════════════════════════════════════

def _profile_worker(task):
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
    theta_hat_np = theta_hat.detach().cpu().numpy()
    base_grad_norm = fit_info.get("grad_norm", np.nan)

    results = []

    for j, x_star in enumerate(test_pts):
        psi_true = float(net_output(theta_true, x_star, D_IN, H1, H2))

        row = {
            "seed": seed,
            "x_val": TEST_X1[j],
            "psi_true": psi_true,
            "base_grad_norm": base_grad_norm,
            "ifel_stat_score": np.nan,
            "ifel_ok_score": False,
            "ifel_stat_gn": np.nan,
            "ifel_ok_gn": False,
            "prof_stat": np.nan,
            "prof_ok": False,
        }

        # IFEL stats
        for variant, suffix in [("score", "score"), ("gauss_newton", "gn")]:
            try:
                ifel = compute_ifel_pseudovalues(
                    theta_hat, X, y, x_star, SIGMA, D_IN, H1, H2,
                    variant=variant, ridge=RIDGE,
                    adjoint_solver="ridge", center=True)
                v = ifel["v"].detach().cpu().numpy()
                res = el_ratio_mean_1d(v, psi_true, mode="el")
                if res["success"]:
                    row[f"ifel_stat_{suffix}"] = float(res["stat"])
                    row[f"ifel_ok_{suffix}"] = True
            except Exception:
                pass

        # Exact profile EL
        try:
            prof_stat, _, prof_ok = profile_el_at_psi_reparam(
                psi_true, theta_hat_np, X, y, SIGMA, x_star,
                D_IN, H1, H2, el_mode="el", n_restarts=5, seed=seed)
            if prof_ok and np.isfinite(prof_stat):
                row["prof_stat"] = float(prof_stat)
                row["prof_ok"] = True
        except Exception:
            pass

        results.append(row)

    return results


def run_profile_benchmark(M=30, n_jobs=8, n_val=200):
    theta_true = fit_teacher(D_IN, H1, H2)
    theta_true_list = theta_true.detach().cpu().numpy().tolist()
    n_jobs = min(n_jobs, mp.cpu_count() or 1)

    print(f"\n{'='*80}")
    print(f"  Profile EL benchmark: n={n_val}, M={M}")
    print(f"{'='*80}")

    tasks = [{"seed": m, "M": M, "n": n_val,
              "theta_true": theta_true_list}
             for m in range(M)]

    all_results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_jobs) as pool:
        for out in tqdm(
                pool.imap_unordered(_profile_worker, tasks, chunksize=1),
                total=M, desc=f"profile n={n_val}"):
            all_results.extend(out)

    # Per-trial table
    print(f"\n{'seed':>5s} | {'x':>5s} | {'prof':>8s} | {'ifel_sc':>8s} | "
          f"{'ifel_gn':>8s} | {'d_sc':>8s} | {'d_gn':>8s} | {'pf_ok':>5s}")
    print("-" * 70)

    for r in sorted(all_results, key=lambda r: (r["seed"], r["x_val"])):
        d_sc = r["ifel_stat_score"] - r["prof_stat"] if (
            r["prof_ok"] and r["ifel_ok_score"]) else np.nan
        d_gn = r["ifel_stat_gn"] - r["prof_stat"] if (
            r["prof_ok"] and r["ifel_ok_gn"]) else np.nan
        print(f"{r['seed']:>5d} | {r['x_val']:>+5.1f} | "
              f"{r['prof_stat']:>8.3f} | {r['ifel_stat_score']:>8.3f} | "
              f"{r['ifel_stat_gn']:>8.3f} | "
              f"{d_sc:>+8.3f} | {d_gn:>+8.3f} | "
              f"{'Y' if r['prof_ok'] else 'N':>5s}")

    # Summary
    print(f"\n--- Summary (all x_vals) ---\n")
    print(f"{'':>20s} | {'Profile':>10s} | {'IFEL-score':>10s} | {'IFEL-GN':>10s}")
    print("-" * 60)

    for label, key, ok_key in [
        ("Profile", "prof_stat", "prof_ok"),
        ("IFEL-score", "ifel_stat_score", "ifel_ok_score"),
        ("IFEL-GN", "ifel_stat_gn", "ifel_ok_gn"),
    ]:
        vals = np.array([r[key] for r in all_results if r[ok_key]])
        pass  # computed below

    # Gather matched triples (all three succeeded)
    matched = [r for r in all_results
               if r["prof_ok"] and r["ifel_ok_score"] and r["ifel_ok_gn"]]

    prof = np.array([r["prof_stat"] for r in matched])
    ifel_sc = np.array([r["ifel_stat_score"] for r in matched])
    ifel_gn = np.array([r["ifel_stat_gn"] for r in matched])

    if len(matched) > 0:
        print(f"{'n_matched':>20s} | {len(matched):>10d} | {len(matched):>10d} | {len(matched):>10d}")
        print(f"{'mean stat':>20s} | {np.mean(prof):>10.4f} | {np.mean(ifel_sc):>10.4f} | {np.mean(ifel_gn):>10.4f}")
        print(f"{'median stat':>20s} | {np.median(prof):>10.4f} | {np.median(ifel_sc):>10.4f} | {np.median(ifel_gn):>10.4f}")
        print(f"{'frac(stat>3.84)':>20s} | {np.mean(prof > CHI2_95):>10.3f} | {np.mean(ifel_sc > CHI2_95):>10.3f} | {np.mean(ifel_gn > CHI2_95):>10.3f}")
        print(f"{'coverage(95%)':>20s} | {np.mean(prof <= CHI2_95):>10.1%} | {np.mean(ifel_sc <= CHI2_95):>10.1%} | {np.mean(ifel_gn <= CHI2_95):>10.1%}")

        d_sc = ifel_sc - prof
        d_gn = ifel_gn - prof
        print(f"{'mean delta':>20s} | {'--':>10s} | {np.mean(d_sc):>+10.4f} | {np.mean(d_gn):>+10.4f}")
        print(f"{'median delta':>20s} | {'--':>10s} | {np.median(d_sc):>+10.4f} | {np.median(d_gn):>+10.4f}")
    else:
        print("  No matched triples (all three methods succeeded).")

    # Per x_val breakdown
    print(f"\n--- Per x_val coverage (95%) ---")
    for x_val in TEST_X1:
        m = [r for r in matched if r["x_val"] == x_val]
        if not m:
            continue
        p = np.array([r["prof_stat"] for r in m])
        s = np.array([r["ifel_stat_score"] for r in m])
        g = np.array([r["ifel_stat_gn"] for r in m])
        print(f"  x={x_val:>+5.1f}: profile={np.mean(p <= CHI2_95):.1%}, "
              f"ifel_score={np.mean(s <= CHI2_95):.1%}, "
              f"ifel_gn={np.mean(g <= CHI2_95):.1%}  (n={len(m)})")

    # Success rates
    n_total = len(all_results)
    n_prof = sum(1 for r in all_results if r["prof_ok"])
    n_sc = sum(1 for r in all_results if r["ifel_ok_score"])
    n_gn = sum(1 for r in all_results if r["ifel_ok_gn"])
    print(f"\n  Success rates: profile={n_prof}/{n_total}, "
          f"ifel_score={n_sc}/{n_total}, ifel_gn={n_gn}/{n_total}")


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "both"
    M1 = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    M2 = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    if cmd in ("stages", "both"):
        run_stage_diagnostics(M=M1, n_jobs=n_jobs)
    if cmd in ("profile", "both"):
        run_profile_benchmark(M=M2, n_jobs=n_jobs)

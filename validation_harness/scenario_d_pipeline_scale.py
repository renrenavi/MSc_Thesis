"""
scenario_d_pipeline_scale.py  (SYNTHETIC)
-----------------------------------------
Pass criterion (a2), added 2026-10-12 (docs/decisions.md): scenario (a)
uses 16 sites so that the exact answer is known, but a problem that small
is easy, and code with a broken initial population still passed it. This
scenario uses the full-size synthetic placeholder problem that
run_pipeline.py uses (about 880 eligible sites, 20-40 stations).

No exact front exists at this size, so the test uses a known lower bound:
the greedy max-coverage baseline. A converged front must reach at least
the coverage that this simple heuristic reaches.

  criterion:  for run_robust() (unseeded run + greedy-seeded run, merged,
              as the pipeline uses), the best coverage on the front is at
              least the greedy baseline's coverage, on every seed.
  for information only: the same figure for a single unseeded run, and
              its hypervolume as a percentage of run_robust()'s.
"""

import numpy as np

from common import run_single, run_merged, front_cov_gini, siting_problem, val
import unit_checks

# the pipeline's own optimiser budget
POP_SIZE, N_GENERATIONS = siting_problem.NSGA_POP_SIZE, siting_problem.NSGA_GENERATIONS
SEEDS = (42, 1, 2, 3, 4)
TOL = 1e-9


def run():
    problem = unit_checks.build_pipeline_problem()
    greedy = val.greedy_density_only_baseline(problem, budget=siting_problem.K_MAX)
    exact = val.exact_max_coverage_baseline(problem, budget=siting_problem.K_MAX)
    robust_rows = []
    for s in SEEDS:
        cov, gin, _ = front_cov_gini(run_merged(problem, s, POP_SIZE, N_GENERATIONS))
        robust_rows.append(dict(seed=s, front_size=int(len(cov)), coverage_min=float(cov.min()),
                                coverage_max=float(cov.max()), gini_min=float(gin.min()),
                                gini_max=float(gin.max()), hypervolume=float(val.hypervolume_2d(cov, gin)),
                                reaches_greedy_coverage=bool(cov.max() >= greedy["coverage_pct"] - TOL)))
        print(f"  (a2) run_robust, seed {s}: front {len(cov):3d}, coverage {cov.min():.1f}-{cov.max():.1f}%, "
              f"gini {gin.min():.3f}-{gin.max():.3f}, HV {robust_rows[-1]['hypervolume']:.2f}")
    cov_r_max = np.array([r["coverage_max"] for r in robust_rows])
    hv_robust = robust_rows[0]["hypervolume"]          # seed 42, the pipeline's seed
    rows = []
    for s in SEEDS:
        cov, gin, _ = front_cov_gini(run_single(problem, s, POP_SIZE, N_GENERATIONS))
        rows.append(dict(seed=s, front_size=int(len(cov)), coverage_min=float(cov.min()),
                         coverage_max=float(cov.max()), gini_min=float(gin.min()), gini_max=float(gin.max()),
                         hypervolume=float(val.hypervolume_2d(cov, gin))))
        print(f"  (d) single run, seed {s}: front {len(cov):3d}, coverage {cov.min():.1f}-{cov.max():.1f}%, "
              f"gini {gin.min():.3f}-{gin.max():.3f}, HV {rows[-1]['hypervolume']:.2f}")
    hv = np.array([r["hypervolume"] for r in rows])
    cmax = np.array([r["coverage_max"] for r in rows])
    out = {
        "data_type": "SYNTHETIC",
        "n_eligible_sites": int(len(problem["elig_idx"])),
        "greedy": dict(coverage_pct=float(greedy["coverage_pct"]), gini=float(greedy["gini"])),
        "exact_coverage_optimum": (dict(coverage_pct=float(exact["coverage_pct"]), gini=float(exact["gini"]),
                                        proven_optimal=exact["proven_optimal"]) if exact else None),
        "run_robust_reaches_exact_optimum_on_every_seed": (
            bool(all(r["coverage_max"] >= exact["coverage_pct"] - TOL for r in robust_rows)) if exact else None),
        "pop_size": POP_SIZE, "n_generations": N_GENERATIONS,
        "run_robust_runs": robust_rows,
        "run_robust_best_coverage_min_over_seeds": float(cov_r_max.min()),
        "run_robust_best_coverage_pct_of_greedy": float(cov_r_max.min() / greedy["coverage_pct"] * 100),
        "run_robust_hv_mean": float(np.mean([r["hypervolume"] for r in robust_rows])),
        "criterion": "run_robust: best coverage on the front >= greedy baseline's coverage, on every seed",
        "pass": bool(all(r["reaches_greedy_coverage"] for r in robust_rows)),
        "single_runs": rows,
        "single_run_hv_mean": float(hv.mean()), "single_run_hv_sd": float(hv.std()),
        "single_run_hv_pct_of_run_robust": float(hv.mean() / hv_robust * 100),
        "single_run_best_coverage_mean": float(cmax.mean()),
        "single_run_best_coverage_pct_of_greedy": float(cmax.mean() / greedy["coverage_pct"] * 100),
    }
    if exact:
        print(f"  (a2) exact coverage optimum {exact['coverage_pct']:.2f}% "
              f"({'proven' if exact['proven_optimal'] else 'not proven'}); reached by run_robust on every seed: "
              f"{out['run_robust_reaches_exact_optimum_on_every_seed']}")
    print(f"  (a2) greedy coverage {greedy['coverage_pct']:.2f}% | run_robust best coverage, lowest of "
          f"{len(SEEDS)} seeds: {cov_r_max.min():.2f}% -> {'PASS' if out['pass'] else 'FAIL'}")
    print(f"  (d) information only: single-run best coverage is "
          f"{out['single_run_best_coverage_pct_of_greedy']:.0f}% of greedy's | single-run HV is "
          f"{out['single_run_hv_pct_of_run_robust']:.0f}% of run_robust's ({hv_robust:.2f})")
    return out

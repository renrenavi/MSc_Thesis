"""
experiment_coverage_optimum.py  (SYNTHETIC)
-------------------------------------------
What is the best coverage that K_MAX stations can possibly reach on the
full-size synthetic placeholder problem? Coverage alone (ignoring equity)
is a maximum-coverage location problem, which an integer-programming
solver can solve exactly at this size:

    maximise   sum_j demand_j * y_j
    subject to y_j <= sum of x_i over the sites i that cover point j
               sum_i x_i <= K_MAX
               x_i, y_j in {0, 1}

Spacing is left out of the model. On the 400 m grid no two sites are
closer than the 300 m minimum, so it cannot bind; on a finer grid the
result is still an upper bound. The solution is checked for spacing
anyway. The linear relaxation (x, y allowed to be fractional) gives an
upper bound that needs no integer search.

This tells us how far the greedy baseline and NSGA-II are from the true
optimum at the coverage end of the front.

    python validation_harness/experiment_coverage_optimum.py
"""

import json
import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from common import RESULTS_DIR, siting_problem, val
import unit_checks

TIME_LIMIT_S = 300


def solve(problem, integer):
    cover = problem["cover_csr"]                      # (n_sites, n_points)
    demand = problem["demand_weight"]
    n_sites, _ = cover.shape
    reachable = np.where(np.asarray(cover.sum(axis=0)).ravel() > 0)[0]
    n_pts = len(reachable)
    c = np.concatenate([np.zeros(n_sites), -demand[reachable]])        # milp minimises
    # y_j - sum_i cover[i, j] x_i <= 0
    a_cover = sparse.hstack([-cover[:, reachable].T, sparse.identity(n_pts)], format="csr")
    a_budget = sparse.csr_matrix(np.concatenate([np.ones(n_sites), np.zeros(n_pts)])[None, :])
    constraints = [LinearConstraint(a_cover, -np.inf, 0.0),
                   LinearConstraint(a_budget, 0.0, float(siting_problem.K_MAX))]
    # y may stay continuous: with x binary, an optimal y is 0/1 by itself
    integrality = np.concatenate([np.ones(n_sites), np.zeros(n_pts)]) if integer else np.zeros(n_sites + n_pts)
    t0 = time.time()
    res = milp(c, constraints=constraints, integrality=integrality, bounds=Bounds(0.0, 1.0),
               options=dict(time_limit=TIME_LIMIT_S, mip_rel_gap=0.0))
    return res, n_sites, time.time() - t0


def run():
    problem = unit_checks.build_pipeline_problem()
    total = problem["demand_weight"].sum()
    greedy = val.greedy_density_only_baseline(problem, budget=siting_problem.K_MAX)

    lp, n_sites, lp_seconds = solve(problem, integer=False)
    lp_bound = float(-lp.fun / total * 100)

    ip, _, ip_seconds = solve(problem, integer=True)
    x = np.round(ip.x[:n_sites]).astype(int)
    obj = siting_problem.evaluate(x, problem)          # scored by the project's own evaluate()
    exact_cov = float(-obj[0] * 100)
    proven = bool(ip.status == 0)
    dual_bound = float(-ip.mip_dual_bound / total * 100) if getattr(ip, "mip_dual_bound", None) is not None else None

    out = {
        "data_type": "SYNTHETIC",
        "note": "Coverage-only optimum on the SYNTHETIC placeholder problem -- not Kathmandu results.",
        "n_eligible_sites": int(n_sites), "k_max": int(siting_problem.K_MAX),
        "greedy": dict(coverage_pct=float(greedy["coverage_pct"]), gini=float(greedy["gini"])),
        "lp_relaxation_upper_bound_pct": lp_bound,
        "integer_optimum": dict(coverage_pct=exact_cov, gini=float(obj[1]), n_stations=int(x.sum()),
                                proven_optimal=proven, solver_status=str(ip.message),
                                solver_upper_bound_pct=dual_bound,
                                spacing_feasible=bool(siting_problem.spacing_feasible(np.where(x == 1)[0], problem)),
                                sites_shared_with_greedy=int((x & greedy["individual"]).sum()),
                                seconds=round(ip_seconds, 1)),
        "greedy_gap_to_optimum_pct_points": exact_cov - float(greedy["coverage_pct"]),
        "greedy_pct_of_optimum": float(greedy["coverage_pct"]) / exact_cov * 100,
    }
    print(f"greedy coverage              : {greedy['coverage_pct']:.4f}%  (gini {greedy['gini']:.3f})")
    print(f"LP relaxation upper bound    : {lp_bound:.4f}%  ({lp_seconds:.1f} s)")
    print(f"integer optimum, {x.sum()} stations: {exact_cov:.4f}%  (gini {obj[1]:.3f}; "
          f"{'proven optimal' if proven else 'NOT proven: ' + str(ip.message)}; {ip_seconds:.1f} s)")
    print(f"greedy reaches {out['greedy_pct_of_optimum']:.2f}% of the optimum; "
          f"{out['integer_optimum']['sites_shared_with_greedy']} of {x.sum()} sites shared with greedy")
    out_dir = RESULTS_DIR / "search_quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "coverage_optimum.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_dir / 'coverage_optimum.json'}")
    return out, x


if __name__ == "__main__":
    run()

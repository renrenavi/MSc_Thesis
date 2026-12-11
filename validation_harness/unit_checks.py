"""
unit_checks.py  (SYNTHETIC)
---------------------------
Small yes/no checks of the building blocks, on the same synthetic
400 m placeholder problem that run_pipeline.py uses. Each check returns
(passed, detail) instead of raising, so the harness can report them for
both the "before" and the "after" code.
"""

import numpy as np

import common  # noqa: F401  (puts src/ on the path)
from common import callbacks, init_kwargs, siting_problem, val, NSGA2
import synthetic_data
import fuzzy_ahp


def build_pipeline_problem():
    xs, ys, bbox = synthetic_data.generate_candidate_sites(cell_size_m=siting_problem.GRID_CELL_SIZE_M)
    layers = synthetic_data.generate_synthetic_layers(xs, ys, bbox)
    weights, _, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    mean_suit, _, _, _ = fuzzy_ahp.suitability_surface(layers["criterion_layers"], weights)
    demand = siting_problem.DEMAND_WEIGHT_POPULATION * synthetic_data._minmax(layers["population_raw"]) + \
             siting_problem.DEMAND_WEIGHT_POI * synthetic_data._minmax(layers["poi_raw"])
    return siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])


def _feasible(ind, problem):
    sel = np.where(ind == 1)[0]
    if not (siting_problem.K_MIN <= len(sel) <= siting_problem.K_MAX):
        return False
    return bool(siting_problem.spacing_feasible(sel, problem))


def check_initial_population_diversity(problem):
    """NSGA-II's starting population should be (almost) all different."""
    evaluate_fn, repair_fn = callbacks(problem)
    opt = NSGA2(n_genes=len(problem["elig_idx"]), evaluate_fn=evaluate_fn, repair_fn=repair_fn,
                pop_size=60, seed=42, **init_kwargs(problem))
    pop = [opt._random_individual() for _ in range(60)]
    distinct = len({p.tobytes() for p in pop})
    sizes = sorted({int(p.sum()) for p in pop})
    ok = distinct >= 54 and all(_feasible(p, problem) for p in pop)
    return ok, f"{distinct}/60 distinct starting individuals; station counts {sizes[0]}-{sizes[-1]}; all feasible: {all(_feasible(p, problem) for p in pop)}"


def check_random_baseline_is_random(problem):
    """A random baseline should pick top-suitability sites about as often
    as chance would. Reference: the 200 highest-suitability eligible sites."""
    _, repair_fn = callbacks(problem)
    n = len(problem["elig_idx"])
    top = np.zeros(n, dtype=bool)
    top[np.argsort(-problem["e_suit"])[:200]] = True
    rng = np.random.default_rng(100)
    if hasattr(siting_problem, "random_individual"):
        inds = [siting_problem.random_individual(rng, problem) for _ in range(50)]
    else:  # the baseline as it was written on 2026-10-12
        inds = [repair_fn(rng.integers(0, 2, size=n), rng) for _ in range(50)]
    share = float(np.mean([top[np.where(i == 1)[0]].mean() for i in inds]))
    chance = 200 / n
    ok = abs(share - chance) <= 0.10
    return ok, f"share of chosen sites in the top 200 by suitability: {share:.2f} (chance level {chance:.2f})"


def check_gini_ignores_empty_zones():
    """A zone with no demand cannot be covered or uncovered, so adding one
    must not change the equity score."""
    xs = np.array([200.0, 600.0, 200.0, 600.0, 5000.0])
    ys = np.array([200.0, 200.0, 600.0, 600.0, 5000.0])
    demand = np.array([1.0, 1.0, 1.0, 1.0, 0.0])      # the far cell has no demand
    suit = np.ones(5)
    with common.problem_config(K_MIN=1, K_MAX=1, SUITABILITY_PERCENTILE_FLOOR=0):
        problem = siting_problem.build_problem(xs, ys, demand, suit, np.zeros(5), n_zones_side=2)
        ind = np.zeros(len(problem["elig_idx"]), dtype=int)
        ind[0] = 1                                     # one station, in the populated corner
        cov, g = siting_problem.evaluate(ind, problem)
    populated_zone_ratios = []
    for z in np.unique(problem["zone_id"][demand > 0]):
        mask = problem["zone_id"] == z
        d = np.sqrt((xs[mask] - xs[0]) ** 2 + (ys[mask] - ys[0]) ** 2)
        populated_zone_ratios.append(demand[mask][d <= siting_problem.SERVICE_RADIUS_M].sum() / demand[mask].sum())
    expected = siting_problem.gini(np.array(populated_zone_ratios))
    ok = abs(g - expected) < 1e-12
    return ok, f"gini with an empty zone present = {g:.4f}; gini over populated zones only = {expected:.4f}"


def run():
    problem = build_pipeline_problem()
    checks = [
        ("initial_population_diversity", lambda: check_initial_population_diversity(problem)),
        ("random_baseline_is_random", lambda: check_random_baseline_is_random(problem)),
        ("gini_ignores_empty_zones", check_gini_ignores_empty_zones),
    ]
    out = {"data_type": "SYNTHETIC", "checks": []}
    for name, fn in checks:
        ok, detail = fn()
        out["checks"].append(dict(name=name, passed=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    out["pass"] = bool(all(c["passed"] for c in out["checks"]))
    return out

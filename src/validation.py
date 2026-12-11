"""
validation.py
--------------
Phase 5: validate the NSGA-II results against existing infrastructure, a
repeated random baseline, and a greedy density-only (coverage-maximising,
equity-blind) baseline -- per thesis Section 9's stated validation plan
-- plus a 2D hypervolume indicator, the standard evolutionary-computation
metric for how much of the objective space a Pareto front dominates.
"""

import numpy as np

import siting_problem
from siting_problem import zone_coverage_gini


def coverage_and_gini_for_points(station_x, station_y, xs, ys, demand, zone_id, n_zones,
                                   service_radius=None):
    """Coverage% and Gini for an arbitrary set of station coordinates
    (not necessarily on the candidate grid) -- used for the
    existing-infrastructure baseline."""
    if service_radius is None:
        service_radius = siting_problem.SERVICE_RADIUS_M
    if len(station_x) == 0:
        return 0.0, 1.0
    d = np.sqrt((xs[:, None] - station_x[None, :]) ** 2 + (ys[:, None] - station_y[None, :]) ** 2)
    min_dist = d.min(axis=1)
    covered = min_dist <= service_radius
    total_demand = demand.sum()
    coverage = demand[covered].sum() / total_demand if total_demand > 0 else 0.0

    return coverage * 100, zone_coverage_gini(demand, covered, zone_id, n_zones)


def random_baseline(problem, repair_fn, n_repeats=50, seed=100, n_stations=None):
    """Repeatedly build a random feasible individual (random station
    count within the budget, or exactly n_stations if given; random
    spacing-compatible sites) and evaluate it. Two variants are reported:
    the budget range NSGA-II searches over, and a fixed K_MAX stations,
    which is the fairer comparison on coverage since coverage rises with
    the number of stations. Returns arrays of coverage%/gini across repeats -- the point of
    this baseline is to show how much of that spread NSGA-II's Pareto
    front dominates.

    The individuals come from siting_problem.random_individual(), not from
    a coin flip per site followed by repair(): repair() trims an
    over-budget selection to its highest-suitability sites, which turned
    the "random" baseline into "the best 40 of a random half". repair_fn
    is still applied afterwards, but an already-feasible individual passes
    through it unchanged."""
    from siting_problem import evaluate, random_individual
    rng = np.random.default_rng(seed)
    coverages, ginis = [], []
    for _ in range(n_repeats):
        ind = random_individual(rng, problem, n_stations=n_stations)
        ind = repair_fn(ind, rng)
        obj = evaluate(ind, problem)
        coverages.append(-obj[0] * 100)
        ginis.append(obj[1])
    return np.array(coverages), np.array(ginis)


def greedy_density_only_baseline(problem, budget):
    """
    Classic greedy maximum-coverage heuristic: repeatedly add the
    eligible, spacing-compatible site that captures the most NEW demand,
    until `budget` stations are chosen. This ignores equity entirely by
    construction -- it's the "just maximise coverage" baseline the
    equity objective is meant to improve on.
    """
    cover = problem["cover_csr"]  # (n_eligible, n_demand) 0/1, sparse
    demand = problem["demand_weight"]
    n_elig = cover.shape[0]

    covered_so_far = np.zeros(cover.shape[1], dtype=bool)
    selected = []
    available = np.ones(n_elig, dtype=bool)

    for _ in range(budget):
        newly_covered_demand = cover @ np.where(covered_so_far, 0.0, demand)
        newly_covered_demand = np.where(available, newly_covered_demand, -1)
        if newly_covered_demand.max() <= 0:
            break
        best = int(np.argmax(newly_covered_demand))
        selected.append(best)
        covered_so_far |= siting_problem.covered_mask([best], problem)
        # enforce spacing: disqualify anything too close to the newly chosen site
        available[siting_problem.conflicts_of(best, problem)] = False
        available[best] = False

    selected = np.array(selected)
    ind = np.zeros(n_elig, dtype=int)
    ind[selected] = 1

    from siting_problem import evaluate
    obj = evaluate(ind, problem)
    return dict(individual=ind, coverage_pct=-obj[0] * 100, gini=obj[1], n_selected=len(selected))


def exact_max_coverage_baseline(problem, budget, time_limit_s=120):
    """
    The best coverage that `budget` stations can reach, ignoring equity,
    found exactly with an integer programme (scipy's HiGHS solver):

        maximise   sum_j demand_j * y_j
        subject to y_j <= sum of x_i over the sites i that cover point j
                   sum_i x_i <= budget
                   x_i + x_k <= 1 for every pair of sites closer than the
                                  minimum spacing
                   x_i in {0, 1},  0 <= y_j <= 1

    (y can stay continuous: once x is 0/1, the best y is 0/1 by itself.)

    Returns a dict like greedy_density_only_baseline(), plus
    proven_optimal (False if the solver stopped at the time limit with a
    feasible but unproven solution), or None if no solution was found.
    Like the greedy solution this is one end of the trade-off only: it
    says nothing about equity.
    """
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp
    from siting_problem import evaluate, conflicts_of

    cover = problem["cover_csr"]
    demand = problem["demand_weight"]
    n_sites = cover.shape[0]
    reachable = np.where((np.asarray(cover.sum(axis=0)).ravel() > 0) & (demand > 0))[0]
    n_pts = len(reachable)
    c = np.concatenate([np.zeros(n_sites), -demand[reachable]])          # milp minimises
    constraints = [
        LinearConstraint(sparse.hstack([-cover[:, reachable].T, sparse.identity(n_pts)], format="csr"),
                         -np.inf, 0.0),
        LinearConstraint(sparse.csr_matrix(np.concatenate([np.ones(n_sites), np.zeros(n_pts)])[None, :]),
                         0.0, float(budget)),
    ]
    pairs = [(i, int(k)) for i in range(n_sites) for k in conflicts_of(i, problem) if k > i]
    if pairs:
        rows = np.repeat(np.arange(len(pairs)), 2)
        cols = np.array(pairs).ravel()
        spacing = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(pairs), n_sites + n_pts))
        constraints.append(LinearConstraint(spacing, 0.0, 1.0))
    integrality = np.concatenate([np.ones(n_sites), np.zeros(n_pts)])
    res = milp(c, constraints=constraints, integrality=integrality, bounds=Bounds(0.0, 1.0),
               options=dict(time_limit=time_limit_s, mip_rel_gap=0.0))
    if res.x is None:
        return None
    ind = np.round(res.x[:n_sites]).astype(int)
    obj = evaluate(ind, problem)
    return dict(individual=ind, coverage_pct=-obj[0] * 100, gini=obj[1], n_selected=int(ind.sum()),
                proven_optimal=bool(res.status == 0), solver_message=str(res.message))


def coverage_seeds(problem, budget=None, time_limit_s=120):
    """The two coverage-end reference solutions that seed run_robust():
    the greedy baseline and the exact coverage optimum. Returns a dict with
    both (exact is None if the solver found nothing) and `individuals`,
    the list to pass as run_robust(heuristic_individual=...)."""
    if budget is None:
        budget = siting_problem.K_MAX
    greedy = greedy_density_only_baseline(problem, budget=budget)
    exact = exact_max_coverage_baseline(problem, budget=budget, time_limit_s=time_limit_s)
    individuals = [greedy["individual"]] + ([exact["individual"]] if exact is not None else [])
    return dict(greedy=greedy, exact=exact, individuals=individuals)


def hypervolume_2d(coverage_pct, gini_vals, ref_coverage=0.0, ref_gini=1.0):
    """
    2D hypervolume of the (coverage%, gini) front relative to the
    reference/nadir point (worst-possible coverage=0%, worst-possible
    gini=1). Both objectives are converted to a minimisation frame
    internally (minimise -coverage, minimise gini) so this is a
    standard hypervolume sweep. Larger = better (front dominates more
    of the objective space).
    """
    obj1 = -np.asarray(coverage_pct)  # minimise
    obj2 = np.asarray(gini_vals)      # minimise
    ref1, ref2 = -ref_coverage, ref_gini

    order = np.argsort(obj1)
    obj1, obj2 = obj1[order], obj2[order]

    hv = 0.0
    prev_obj2 = ref2
    for o1, o2 in zip(obj1, obj2):
        if o2 < prev_obj2:
            width = ref1 - o1
            height = prev_obj2 - o2
            if width > 0 and height > 0:
                hv += width * height
            prev_obj2 = o2
    return hv


def non_dominated_subset(coverage_pct, gini_vals):
    """Filter an arbitrary point cloud down to its own non-dominated
    (Pareto) subset, for a fair hypervolume comparison against the
    random baseline."""
    pts = np.column_stack([-np.asarray(coverage_pct), np.asarray(gini_vals)])
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(pts[j] <= pts[i]) and np.any(pts[j] < pts[i]):
                keep[i] = False
                break
    return coverage_pct[keep], gini_vals[keep]

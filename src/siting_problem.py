"""
siting_problem.py
------------------
Wires the (synthetic, for now) geospatial layers into the concrete
NSGA-II problem the thesis specifies: choose a subset of candidate sites
that jointly (1) maximise population-weighted demand coverage within a
500 m service radius and (2) minimise the Gini coefficient of coverage
across sub-zones (spatial equity), subject to a station-count budget,
a minimum inter-station spacing, and grid-eligibility (already baked
into which sites are "eligible" -- see build_problem).

Objective vector handed to NSGA2 is [-coverage, gini] (both minimised).
"""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


# Candidate / demand grid cell size, read by all three runners. 400 m is the
# development grid. The final runs are to use FINAL_GRID_CELL_SIZE_M
# (docs/decisions.md, 2026-10-12): at 400 m the 300 m spacing rule can never
# bind and service radii of 400 m and 500 m are indistinguishable.
# Switching is a one-line change here, but note that build_problem() holds a
# dense (eligible sites x all cells) distance matrix: at 100 m that is about
# 16x more cells and roughly 250x the memory, so it will need a sparser
# formulation before it can run on a laptop.
GRID_CELL_SIZE_M = 400.0
FINAL_GRID_CELL_SIZE_M = 100.0

SERVICE_RADIUS_M = 500.0  # thesis Section 14: empirical 400-600m walk threshold
MIN_SPACING_M = 300.0
# NSGA-II budget used by all runners (docs/decisions.md, 2026-10-13): 200
# generations gave about 2% more hypervolume than 60 on the synthetic
# problem, for about 3.6 times the runtime. Development runs and the
# validation harness use 60; final runs use 200.
NSGA_POP_SIZE = 60
NSGA_GENERATIONS = 60           # development budget (the default)
NSGA_GENERATIONS_FINAL = 200    # final runs: pass --final to a runner

# Swap mutation (optional, off in the runners): how far a station may be
# moved in one step. Tested on 2026-10-13 and found not to help; see
# docs/decisions.md and validation_harness/experiment_search_quality.py.
SWAP_RADIUS_M = 1000.0
# Grid-proximity proxy: a site is eligible only if it lies within this
# STRAIGHT-LINE distance of a mapped substation. It stands in for "a grid
# connection is feasible here"; it is not a model of the distribution
# network, feeder capacity or connection cost. 2.5 km is a placeholder
# value; the sensitivity analysis tests 1 km and 5 km
# (docs/decisions.md, 2026-10-13).
GRID_PROXIMITY_PROXY_M = 2500.0
SUITABILITY_PERCENTILE_FLOOR = 40  # pre-filtering threshold (thesis Section 11)
K_MIN, K_MAX = 20, 40  # station-count budget, matches the range implied by the thesis's own pipeline figure
# Demand surface used by the coverage objective: a weighted sum of min-max
# normalised population and POI density. The 0.7 / 0.3 split is a modelling
# assumption, not an estimate (docs/decisions.md, 2026-10-12). The runners
# read it from here and write it into their summaries.
DEMAND_WEIGHT_POPULATION, DEMAND_WEIGHT_POI = 0.7, 0.3
# Equity objective: zones with no demand at all are left out of the Gini.
# Such a zone can be neither covered nor left uncovered; counting it as "0%
# covered" would raise the Gini of every solution by the same empty zones
# (hills, forest) regardless of where stations go. Set to False to restore
# the earlier behaviour. See docs/decisions.md, 2026-10-12.
GINI_EXCLUDE_EMPTY_ZONES = True


# Real administrative zones for the equity objective, set once per run by
# run_setup.prepare() on real data. build_problem() uses them whenever it
# is not handed zones explicitly and they match the grid; otherwise it
# falls back to the box grid.
DEFAULT_ZONE_ID, DEFAULT_N_ZONES = None, None


def demand_weighting_record():
    """The demand weighting as a dict, for run summaries."""
    return dict(population=DEMAND_WEIGHT_POPULATION, poi=DEMAND_WEIGHT_POI,
                form="w_population * minmax(population) + w_poi * minmax(POI density)",
                status="modelling assumption, see docs/decisions.md")


def build_problem(xs, ys, demand_weight, mean_suitability, grid_dist_m,
                   n_zones_side=4, zone_id=None, n_zones=None):
    """
    Filters candidate sites down to the *eligible* set (within the
    grid-proximity proxy distance of a substation AND above the suitability
    floor), assigns every demand point to a zone for
    the equity objective, and returns a dict of everything
    evaluate()/repair() need.

    Zones: pass zone_id (one integer per cell, 0..n_zones-1, or -1 for
    cells outside every zone) and n_zones to use real administrative
    units. Cells with zone -1 still count towards coverage but belong to
    no zone in the Gini. If zone_id is omitted, an n_zones_side x
    n_zones_side box grid is used as a stand-in.
    """
    eligible_mask = (grid_dist_m <= GRID_PROXIMITY_PROXY_M) & (
        mean_suitability >= np.percentile(mean_suitability, SUITABILITY_PERCENTILE_FLOOR)
    )
    elig_idx = np.where(eligible_mask)[0]

    ex, ey = xs[elig_idx], ys[elig_idx]
    e_suit = mean_suitability[elig_idx]

    # Neighbour lists instead of full distance matrices. The objectives only
    # ever ask two questions: "which demand points lie within the service
    # radius of site i?" and "which sites are closer to site i than the
    # minimum spacing?". Storing just those answers needs memory in
    # proportion to the number of sites, where the full (sites x demand
    # points) and (sites x sites) matrices grow with its square and do not
    # fit in memory on a 100 m grid. The full candidate grid is also the
    # demand-point grid, as before.
    #
    # The service radius and spacing are fixed into the problem here, so
    # build the problem again after changing SERVICE_RADIUS_M or
    # MIN_SPACING_M (the sensitivity sweep does).
    cover_indptr, cover_indices = _neighbour_lists(ex, ey, xs, ys, SERVICE_RADIUS_M, strict=False)
    conflict_indptr, conflict_indices = _neighbour_lists(ex, ey, ex, ey, MIN_SPACING_M, strict=True,
                                                         drop_self=True)
    cover_csr = sparse.csr_matrix((np.ones(len(cover_indices)), cover_indices, cover_indptr),
                                  shape=(len(elig_idx), len(xs)))

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    zone_col = np.clip(((xs - xmin) / (xmax - xmin) * n_zones_side).astype(int), 0, n_zones_side - 1)
    zone_row = np.clip(((ys - ymin) / (ymax - ymin) * n_zones_side).astype(int), 0, n_zones_side - 1)
    box_zone_id = zone_row * n_zones_side + zone_col  # zone id per demand point (proxy for admin zones)
    if zone_id is None and DEFAULT_ZONE_ID is not None and len(DEFAULT_ZONE_ID) == len(xs):
        zone_id, n_zones = DEFAULT_ZONE_ID, DEFAULT_N_ZONES
    if zone_id is None:
        zone_id, n_zones = box_zone_id, n_zones_side * n_zones_side
    else:
        zone_id = np.asarray(zone_id, dtype=int)
        assert len(zone_id) == len(xs) and n_zones is not None and zone_id.max() < n_zones

    return dict(
        elig_idx=elig_idx,
        ex=ex, ey=ey, e_suit=e_suit,
        # demand points within the service radius of each eligible site (CSR layout:
        # site i's points are cover_indices[cover_indptr[i]:cover_indptr[i + 1]])
        cover_indptr=cover_indptr, cover_indices=cover_indices,
        cover_csr=cover_csr,  # the same lists as a 0/1 sparse matrix (n_eligible, n_demand)
        # eligible sites closer than the minimum spacing to each eligible site
        conflict_indptr=conflict_indptr, conflict_indices=conflict_indices,
        service_radius_m=float(SERVICE_RADIUS_M), min_spacing_m=float(MIN_SPACING_M),
        n_demand=len(xs),
        demand_weight=demand_weight,  # (n_demand,)
        zone_id=zone_id,  # (n_demand,)
        n_zones=int(n_zones),
    )


def _neighbour_lists(src_x, src_y, dst_x, dst_y, radius, strict, drop_self=False):
    """
    For every source point, the indices of the destination points within
    `radius` (distance <= radius, or < radius if strict), as one CSR-style
    pair (indptr, indices) with each point's indices in ascending order.

    A KD-tree finds the candidates; the distance is then recomputed with
    the same sqrt(dx^2 + dy^2) expression the dense matrices used, so that
    points exactly on the radius are classified exactly as before.
    drop_self removes index i from point i's own list (source == destination).
    """
    tree = cKDTree(np.column_stack([dst_x, dst_y]))
    candidates = tree.query_ball_point(np.column_stack([src_x, src_y]), r=radius * (1 + 1e-9) + 1e-6)
    indptr = np.zeros(len(src_x) + 1, dtype=np.int64)
    chunks = []
    for i, cand in enumerate(candidates):
        c = np.sort(np.asarray(cand, dtype=np.int64))
        d = np.sqrt((src_x[i] - dst_x[c]) ** 2 + (src_y[i] - dst_y[c]) ** 2)
        keep = (d < radius) if strict else (d <= radius)
        if drop_self:
            keep &= c != i
        c = c[keep]
        chunks.append(c)
        indptr[i + 1] = indptr[i] + len(c)
    indices = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
    return indptr, indices


def conflicts_of(i, problem):
    """Eligible sites closer than the minimum spacing to eligible site i."""
    ptr = problem["conflict_indptr"]
    return problem["conflict_indices"][ptr[i]:ptr[i + 1]]


def covered_mask(selected, problem):
    """Boolean array over demand points: within the service radius of at
    least one of the selected eligible sites."""
    ptr, idx = problem["cover_indptr"], problem["cover_indices"]
    covered = np.zeros(problem["n_demand"], dtype=bool)
    for s in selected:
        covered[idx[ptr[s]:ptr[s + 1]]] = True
    return covered


def spacing_feasible(selected, problem):
    """True if no two of the selected eligible sites are closer than the
    minimum spacing."""
    taken = np.zeros(len(problem["elig_idx"]), dtype=bool)
    taken[np.asarray(selected, dtype=int)] = True
    return not any(taken[conflicts_of(i, problem)].any() for i in selected)


def zone_coverage_gini(demand, covered, zone_id, n_zones):
    """Gini coefficient of the per-zone coverage ratio (covered demand /
    total demand in the zone). Shared by evaluate() and the baselines in
    validation.py so that they all score equity the same way."""
    in_zone = zone_id >= 0          # cells outside every zone (-1) are in no zone's ratio
    if not in_zone.all():
        zone_id, demand, covered = zone_id[in_zone], demand[in_zone], covered[in_zone]
    zone_total = np.bincount(zone_id, weights=demand, minlength=n_zones)
    zone_covered = np.bincount(zone_id, weights=demand * covered, minlength=n_zones)
    has_demand = zone_total > 0
    zone_ratio = np.where(has_demand, zone_covered / np.maximum(zone_total, 1e-9), 0.0)
    if GINI_EXCLUDE_EMPTY_ZONES:
        zone_ratio = zone_ratio[has_demand]
    return gini(zone_ratio)


def gini(values):
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    if n == 0 or v.sum() <= 1e-12:
        return 0.0
    cum = np.cumsum(v)
    return (n + 1 - 2 * np.sum(cum) / cum[-1]) / n


def evaluate(individual, problem):
    """individual: binary vector, length n_eligible. Returns [-coverage, gini]."""
    selected = np.where(individual == 1)[0]
    if len(selected) == 0:
        return np.array([0.0, 1.0])  # worst case: no coverage, maximal inequality

    covered = covered_mask(selected, problem)

    demand = problem["demand_weight"]
    total_demand = demand.sum()
    coverage = (demand[covered]).sum() / total_demand if total_demand > 0 else 0.0

    # zone-level coverage ratios -> Gini across zones (equity objective)
    g = zone_coverage_gini(demand, covered, problem["zone_id"], problem["n_zones"])

    return np.array([-coverage, g])


def random_individual(rng, problem, n_stations=None):
    """
    A random feasible individual: a station count k drawn uniformly from
    [K_MIN, K_MAX] (or fixed at n_stations if given), then eligible sites
    taken in random order, skipping any that would break the minimum
    spacing, until k are chosen.

    Used for NSGA-II's initial population and for the random baseline.
    Suitability plays no part here, on purpose: repair() prefers
    high-suitability sites, so building the starting population through
    repair() alone made every individual the same (the K_MIN
    highest-suitability sites) and left the search with no diversity.
    """
    n_elig = len(problem["elig_idx"])
    k = int(rng.integers(K_MIN, K_MAX + 1)) if n_stations is None else int(n_stations)
    ind = np.zeros(n_elig, dtype=int)
    n_chosen = 0
    for i in rng.permutation(n_elig):
        if n_chosen >= k:
            break
        if not ind[conflicts_of(i, problem)].any():
            ind[i] = 1
            n_chosen += 1
    return ind


def swap_mutation(individual, rng, problem):
    """
    Move one station: pick a selected site at random and exchange it for a
    randomly chosen unselected eligible site within SWAP_RADIUS_M. The
    number of stations stays the same. If the chosen station has no free
    neighbour the individual is returned unchanged. Spacing is not checked
    here; repair() runs afterwards.
    """
    selected = np.where(individual == 1)[0]
    if len(selected) == 0:
        return individual
    if "swap_indptr" not in problem:
        # built on first use: only runs that ask for this operator pay for it
        problem["swap_indptr"], problem["swap_indices"] = _neighbour_lists(
            problem["ex"], problem["ey"], problem["ex"], problem["ey"], SWAP_RADIUS_M,
            strict=False, drop_self=True)
    s = int(rng.choice(selected))
    ptr = problem["swap_indptr"]
    neighbours = problem["swap_indices"][ptr[s]:ptr[s + 1]]
    free = neighbours[individual[neighbours] == 0]
    if len(free) == 0:
        return individual
    out = individual.copy()
    out[s] = 0
    out[int(rng.choice(free))] = 1
    return out


def repair(individual, rng, problem):
    """Enforce budget [K_MIN, K_MAX] and minimum inter-station spacing,
    preferring to keep higher-suitability sites when trimming."""
    ind = individual.copy()
    selected = np.where(ind == 1)[0]

    # --- spacing repair: greedily accept selected sites in suitability
    # order, rejecting any that are too close to an already-accepted site
    if len(selected) > 0:
        order = selected[np.argsort(-problem["e_suit"][selected])]
        accepted = []
        ind[:] = 0
        for i in order:
            if not ind[conflicts_of(i, problem)].any():
                accepted.append(i)
                ind[i] = 1
        selected = np.array(accepted)

    # --- budget repair ---
    n_sel = len(selected)
    n_elig = len(ind)
    if n_sel < K_MIN:
        remaining = np.setdiff1d(np.arange(n_elig), selected)
        # prefer higher-suitability, spacing-compatible additions
        cand_order = remaining[np.argsort(-problem["e_suit"][remaining])]
        for i in cand_order:
            if len(selected) >= K_MIN:
                break
            if not ind[conflicts_of(i, problem)].any():
                selected = np.append(selected, i)
                ind[i] = 1
    elif n_sel > K_MAX:
        # drop the lowest-suitability selected sites first
        drop_order = selected[np.argsort(problem["e_suit"][selected])]
        n_drop = n_sel - K_MAX
        ind[drop_order[:n_drop]] = 0

    return ind

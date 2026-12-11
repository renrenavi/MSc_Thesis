"""
fuzzy_ahp.py
------------
Fuzzy AHP suitability weighting, implemented from scratch in numpy
(no specialised fuzzy-logic library exists for Chang's extent analysis
regardless of environment, so this would have been hand-written either
way).

Pipeline:
  1. Represent each pairwise criterion comparison as a triangular fuzzy
     number (TFN) (l, m, u).
  2. Buckley's (1985) geometric-mean method converts the fuzzy pairwise
     comparison matrix into crisp, normalised criterion weights (the
     default since 2026-10-13). Chang's (1996) extent analysis, used
     before, is kept as a robustness check (method="chang").
  3. A Monte Carlo loop (default 1,000 iterations, matching the thesis
     methodology) perturbs the pairwise comparisons within plausible
     expert-disagreement bounds and re-runs extent analysis each time,
     producing a *distribution* of weight vectors rather than one fixed
     answer -- this is what lets uncertainty propagate formally into the
     suitability surface instead of being assumed away.

IMPORTANT: the pairwise comparison values below (`DEFAULT_COMPARISONS`)
are illustrative placeholders (literature-plausible, but not sourced
from a real elicitation). Section 9 of the thesis (as amended) commits
to grounding these in a structured elicitation with NEA / Kathmandu
Metropolitan City planners -- swap `DEFAULT_COMPARISONS` for the real
elicited values once that exercise is done. Everything downstream
(extent analysis, Monte Carlo propagation, weight application) is real,
runnable logic that does not change.
"""

import numpy as np

CRITERIA = [
    "population_density",   # demand proxy
    "poi_density",           # demand proxy (commercial activity)
    "road_centrality",       # accessibility
    "grid_proximity",        # feasibility (closer to substation = better)
    "station_redundancy",    # avoid siting too close to existing stations
]

# Saaty 1-9 scale pairwise comparisons expressed as TFNs (l, m, u), read as
# "row criterion is (l,m,u)-times as important as column criterion".
# Placeholder / literature-informed values -- see module docstring.
DEFAULT_COMPARISONS = {
    ("population_density", "poi_density"): (1.0, 1.5, 2.0),
    ("population_density", "road_centrality"): (1.5, 2.0, 2.5),
    ("population_density", "grid_proximity"): (0.5, 1.0, 1.5),
    ("population_density", "station_redundancy"): (2.0, 2.5, 3.0),
    ("poi_density", "road_centrality"): (1.0, 1.5, 2.0),
    ("poi_density", "grid_proximity"): (0.5, 0.8, 1.2),
    ("poi_density", "station_redundancy"): (1.5, 2.0, 2.5),
    ("road_centrality", "grid_proximity"): (0.4, 0.7, 1.0),
    ("road_centrality", "station_redundancy"): (1.0, 1.5, 2.0),
    ("grid_proximity", "station_redundancy"): (1.5, 2.0, 2.5),
}


# Which judgements the runs use. None = the placeholders above. Set through
# use_weight_file() (run_setup's --weights option), never edited by hand.
ACTIVE_COMPARISONS = None     # comparisons dict from an expert aggregate
FIXED_WEIGHTS = None          # crisp weights for a sensitivity case, no Monte Carlo
ACTIVE_LABEL = None           # what the outputs say about the weights


def use_weight_file(path):
    """Make every later call use the weights in a JSON file. Two forms:
      {"label": ..., "comparisons": [[row, column, l, m, u], ...]}
          fuzzy judgements (e.g. the expert aggregate); the Monte Carlo
          perturbs them as it does the placeholders;
      {"label": ..., "weights": {criterion: weight}}
          crisp weights (sensitivity cases), used as they are.
    Returns the label."""
    import json
    global ACTIVE_COMPARISONS, FIXED_WEIGHTS, ACTIVE_LABEL
    with open(path, encoding="utf-8") as fh:
        spec = json.load(fh)
    ACTIVE_COMPARISONS = FIXED_WEIGHTS = None
    if "comparisons" in spec:
        comps = {(a, b): (float(l), float(m), float(u)) for a, b, l, m, u in spec["comparisons"]}
        assert {c for pair in comps for c in pair} == set(CRITERIA), f"{path}: comparisons must cover {CRITERIA}"
        ACTIVE_COMPARISONS = comps
    else:
        w = np.array([float(spec["weights"][c]) for c in CRITERIA])
        assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-6, f"{path}: weights must be >= 0 and sum to 1"
        FIXED_WEIGHTS = w
    ACTIVE_LABEL = spec["label"]
    return ACTIVE_LABEL


def tfn_from_score(score):
    """Saaty score k as a triangular fuzzy number (k-1, k, k+1), with
    1 -> (1, 1, 1) and 9 -> (8, 9, 9)."""
    k = int(score)
    assert 1 <= k <= 9, score
    return (1.0, 1.0, 1.0) if k == 1 else ((8.0, 9.0, 9.0) if k == 9 else (k - 1.0, float(k), k + 1.0))


def expert_comparisons(answers, codes):
    """One expert's answers ({"pair": "P-A", "winner": "A", "score": 3},
    ...) as a comparisons dict for build_fuzzy_matrix."""
    comps = {}
    for a in answers:
        x, y = a["pair"].split("-")
        l, m, u = tfn_from_score(a["score"])
        if a["winner"] == "Equal" or a["winner"] == x:
            comps[(codes[x], codes[y])] = (l, m, u)
        elif a["winner"] == y:
            comps[(codes[x], codes[y])] = (1.0 / u, 1.0 / m, 1.0 / l)
        else:
            raise ValueError(f"winner {a['winner']!r} is not in pair {a['pair']}")
    return comps


def aggregate_comparisons(per_expert):
    """Geometric mean of the experts' fuzzy judgements, bound by bound."""
    keys = set(per_expert[0])
    assert all(set(c) == keys for c in per_expert), "experts answered different pairs"
    return {k: tuple(float(v) for v in np.exp(np.log(np.array([c[k] for c in per_expert])).mean(axis=0)))
            for k in sorted(keys)}


def build_fuzzy_matrix(criteria=CRITERIA, comparisons=None):
    """
    Build the full n x n matrix of TFNs from the upper-triangular
    comparisons dict, filling the diagonal with (1,1,1) and the lower
    triangle with reciprocals (1/u, 1/m, 1/l).
    Returns an (n, n, 3) numpy array.
    """
    comparisons = comparisons or ACTIVE_COMPARISONS or DEFAULT_COMPARISONS
    n = len(criteria)
    idx = {c: i for i, c in enumerate(criteria)}
    M = np.zeros((n, n, 3))
    for i in range(n):
        M[i, i] = (1.0, 1.0, 1.0)
    for (a, b), (l, m, u) in comparisons.items():
        i, j = idx[a], idx[b]
        M[i, j] = (l, m, u)
        M[j, i] = (1.0 / u, 1.0 / m, 1.0 / l)
    return M


def chang_extent_analysis(M):
    """
    Chang's (1996) extent analysis.
    M: (n, n, 3) fuzzy comparison matrix.
    Returns a length-n array of crisp, normalised weights.
    """
    n = M.shape[0]
    # Fuzzy synthetic extent S_i = sum_j M_i,j,: (x) [sum_i sum_j M_i,j,:]^-1
    row_sums = M.sum(axis=1)  # (n, 3): (l, m, u) sum per row
    total = row_sums.sum(axis=0)  # (3,): grand total (l, m, u)
    # reciprocal of total, reversing (l,m,u) -> (1/u, 1/m, 1/l)
    total_inv = np.array([1.0 / total[2], 1.0 / total[1], 1.0 / total[0]])
    S = row_sums * total_inv[None, :]  # (n, 3), each row is a TFN

    # Degree of possibility V(S_i >= S_j) for every pair
    def possibility(Si, Sj):
        l_i, m_i, u_i = Si
        l_j, m_j, u_j = Sj
        if m_i >= m_j:
            return 1.0
        if l_j >= u_i:
            return 0.0
        return (l_j - u_i) / ((m_i - u_i) - (m_j - l_j))

    V = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            V[i, j] = 1.0 if i == j else possibility(S[i], S[j])

    # weight_i = min_j V(S_i >= S_j), j != i
    d = np.array([
        min(V[i, j] for j in range(n) if j != i)
        for i in range(n)
    ])
    weights = d / d.sum()
    return weights


def buckley_weights(M):
    """
    Buckley's (1985) geometric-mean method.
    M: (n, n, 3) fuzzy comparison matrix. Returns crisp, normalised weights.

      1. fuzzy geometric mean of each row, taken separately for the lower,
         middle and upper values;
      2. each row's mean divided by the column total, with the bounds
         crossed so the result is still a fuzzy number:
         (l_i / sum u, m_i / sum m, u_i / sum l);
      3. defuzzified by the centroid (l + m + u) / 3, then normalised.

    Unlike Chang's extent analysis it cannot give a criterion a weight of
    exactly zero merely because another criterion's fuzzy score lies wholly
    above it, which is the usual criticism of the extent analysis.
    """
    n = M.shape[0]
    geo = np.exp(np.log(M).mean(axis=1))                  # (n, 3): geometric mean per row, per bound
    total = geo.sum(axis=0)                               # (3,)
    fuzzy_w = np.column_stack([geo[:, 0] / total[2], geo[:, 1] / total[1], geo[:, 2] / total[0]])
    crisp = fuzzy_w.mean(axis=1)
    return crisp / crisp.sum()


WEIGHT_METHODS = {"buckley": buckley_weights, "chang": chang_extent_analysis}
DEFAULT_WEIGHT_METHOD = "buckley"

# Saaty's random consistency index by matrix size
RANDOM_INDEX = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}
CONSISTENCY_RATIO_LIMIT = 0.10


def consistency_ratio(M):
    """Saaty's consistency ratio of the middle-value (crisp) comparison
    matrix: CR = ((lambda_max - n) / (n - 1)) / RI. To be applied to each
    expert's matrix; a CR above 0.10 means the judgements contradict each
    other too much to be used as they are. Returns a dict."""
    A = np.asarray(M)[:, :, 1] if np.asarray(M).ndim == 3 else np.asarray(M)
    n = A.shape[0]
    lam = float(np.max(np.linalg.eigvals(A).real))
    ci = (lam - n) / (n - 1)
    cr = ci / RANDOM_INDEX[n]
    return dict(n=n, lambda_max=lam, consistency_index=float(ci), random_index=RANDOM_INDEX[n],
                consistency_ratio=float(cr), acceptable=bool(cr <= CONSISTENCY_RATIO_LIMIT))


def weights_by_method(criteria=CRITERIA, comparisons=None):
    """Weights of the unperturbed comparison matrix under every method,
    for reporting side by side."""
    M = build_fuzzy_matrix(criteria, comparisons)
    return {name: {c: float(w) for c, w in zip(criteria, fn(M))} for name, fn in WEIGHT_METHODS.items()}


def _perturb(M, rng, spread_frac=0.15):
    """
    Perturb a fuzzy comparison matrix within plausible expert
    disagreement (spread_frac of each TFN's (u - l) range), independently
    for every off-diagonal upper-triangular entry, keeping l <= m <= u
    and re-deriving reciprocals so the matrix stays consistent.
    """
    n = M.shape[0]
    Mp = M.copy()
    for i in range(n):
        for j in range(i + 1, n):
            l, m, u = M[i, j]
            spread = (u - l) * spread_frac
            dl, dm, du = rng.normal(0, spread, size=3)
            l2, m2, u2 = l + dl, m + dm, u + du
            l2, u2 = min(l2, u2), max(l2, u2)
            m2 = np.clip(m2, l2, u2)
            l2 = max(l2, 1e-6)
            Mp[i, j] = (l2, m2, u2)
            Mp[j, i] = (1.0 / u2, 1.0 / m2, 1.0 / l2)
    return Mp


def monte_carlo_weights(criteria=CRITERIA, comparisons=None, n_iter=1000,
                          spread_frac=0.15, seed=42, method=None):
    """
    Compute the weights n_iter times over perturbed versions of the base
    comparison matrix. method: "buckley" (the default, see
    DEFAULT_WEIGHT_METHOD) or "chang" (extent analysis, kept as a
    robustness check). Returns:
      weight_samples: (n_iter, n_criteria) array
      mean_weights, std_weights: (n_criteria,) arrays
    """
    if FIXED_WEIGHTS is not None and comparisons is None:
        samples = np.tile(FIXED_WEIGHTS, (n_iter, 1))
        return samples, FIXED_WEIGHTS.copy(), np.zeros(len(FIXED_WEIGHTS))
    weight_fn = WEIGHT_METHODS[method or DEFAULT_WEIGHT_METHOD]
    rng = np.random.default_rng(seed)
    M0 = build_fuzzy_matrix(criteria, comparisons)
    n = len(criteria)
    samples = np.zeros((n_iter, n))
    for k in range(n_iter):
        Mk = _perturb(M0, rng, spread_frac)
        samples[k] = weight_fn(Mk)
    return samples, samples.mean(axis=0), samples.std(axis=0)


def suitability_surface(criterion_layers, weight_samples, criteria=CRITERIA):
    """
    Apply the Monte Carlo weight distribution to per-cell, min-max
    normalised (0-1) criterion layers to produce a *probabilistic*
    suitability surface.

    criterion_layers: dict[criterion_name] -> (n_cells,) array in [0, 1]
        (1 = most suitable on that criterion alone)
    weight_samples: (n_iter, n_criteria) from monte_carlo_weights

    Returns:
      mean_suitability: (n_cells,) array
      std_suitability:  (n_cells,) array  -- the uncertainty surface
      p10, p90: (n_cells,) arrays -- 10th/90th percentile bounds
    """
    n_iter = weight_samples.shape[0]
    n_cells = len(next(iter(criterion_layers.values())))
    layer_stack = np.stack([criterion_layers[c] for c in criteria], axis=1)  # (n_cells, n_criteria)
    if n_cells <= MAX_CELLS_IN_ONE_BLOCK:
        return _suitability_block(weight_samples, layer_stack)
    # Large grids (e.g. 100 m): the (n_iter, n_cells) sample matrix would
    # take several hundred MB, plus as much again for the percentiles, so
    # work through the cells in blocks. Every cell's statistics depend only
    # on that cell's own column, so the result is the same.
    parts = [_suitability_block(weight_samples, layer_stack[i:i + MAX_CELLS_IN_ONE_BLOCK])
             for i in range(0, n_cells, MAX_CELLS_IN_ONE_BLOCK)]
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


MAX_CELLS_IN_ONE_BLOCK = 8192


def _suitability_block(weight_samples, layer_stack):
    # suitability_samples[k, cell] = sum_c weight_samples[k, c] * layer_stack[cell, c]
    suitability_samples = weight_samples @ layer_stack.T  # (n_iter, n_cells)
    mean_suit = suitability_samples.mean(axis=0)
    std_suit = suitability_samples.std(axis=0)
    p10 = np.percentile(suitability_samples, 10, axis=0)
    p90 = np.percentile(suitability_samples, 90, axis=0)
    return mean_suit, std_suit, p10, p90

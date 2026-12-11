"""
synthetic_data.py
------------------
*** ALL DATA IN THIS MODULE IS SYNTHETIC / PLACEHOLDER. ***
It exists ONLY to let the Fuzzy AHP + NSGA-II pipeline be built and
verified end-to-end inside this sandbox, which cannot reach
overpass-api.de, worldpop.org, or any other real data host (see
scripts/fetch_osm_data.py and scripts/fetch_worldpop.py for the real
data-collection code -- run those on a machine with normal internet
access, then point run_pipeline.py at the resulting files instead of
this module).

The only "real" fact used here is the Kathmandu Valley's approximate
bounding box (public geographic knowledge, not fabricated). Population
centres, POI density, road network, substations, and existing charging
stations are all generated from parametric random fields chosen to look
*structurally plausible* (a few urban cores, sparser periphery) -- they
do not represent actual measured conditions in Kathmandu Valley and must
never be cited as if they did.
"""

import numpy as np
import networkx as nx

from geo_utils import wgs84_to_utm45n, grid_over_bbox

# Approximate real-world bounding box of the Kathmandu Valley (public
# geographic knowledge -- the three districts of Kathmandu, Lalitpur,
# and Bhaktapur roughly fall within this box).
BBOX_WGS84 = dict(lon_min=85.22, lon_max=85.53, lat_min=27.60, lat_max=27.80)

SEED = 7


def _bbox_utm():
    lons = np.array([BBOX_WGS84["lon_min"], BBOX_WGS84["lon_max"]])
    lats = np.array([BBOX_WGS84["lat_min"], BBOX_WGS84["lat_max"]])
    x, y = wgs84_to_utm45n(lons, lats)
    return x.min(), y.min(), x.max(), y.max()


def _gaussian_bumps(xs, ys, centers, sigma_m, weights=None):
    """Sum of 2-D Gaussian bumps -- used to fake spatially clustered
    fields (population, POIs) around a handful of synthetic urban cores."""
    if weights is None:
        weights = np.ones(len(centers))
    field = np.zeros(len(xs))
    for (cx, cy), w in zip(centers, weights):
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        field += w * np.exp(-d2 / (2 * sigma_m ** 2))
    return field


def generate_candidate_sites(cell_size_m=400):
    """
    Candidate EV-station sites: a regular grid over the study bbox.
    The real thesis pipeline uses 100 m cells; 400 m is used here purely
    to keep the synthetic demo computationally light -- swap for 100 m
    once real data + a real machine (more cells, more compute) are in play.
    """
    xmin, ymin, xmax, ymax = _bbox_utm()
    xs, ys, n_cols, n_rows = grid_over_bbox(xmin, ymin, xmax, ymax, cell_size_m)
    return xs, ys, (xmin, ymin, xmax, ymax)


def generate_synthetic_layers(xs, ys, bbox_utm, seed=SEED):
    """
    Build synthetic (NOT REAL) per-candidate-site criterion layers,
    each min-max normalised to [0, 1] where 1 = most suitable on that
    criterion alone -- matching what fuzzy_ahp.suitability_surface expects.

    Returns a dict with the raw fields plus the normalised criterion
    layers used downstream, and the synthetic point layers (substations,
    existing stations) for plotting / constraint use.
    """
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = bbox_utm
    span_x, span_y = xmax - xmin, ymax - ymin

    # 4 synthetic "urban core" centres (loosely: central Kathmandu,
    # Patan/Lalitpur, Bhaktapur, and a smaller secondary hub) -- positions
    # are arbitrary fractions of the bbox, not real coordinates.
    core_fracs = [(0.45, 0.55), (0.35, 0.35), (0.75, 0.45), (0.55, 0.75)]
    cores = [(xmin + fx * span_x, ymin + fy * span_y) for fx, fy in core_fracs]
    core_weights = rng.uniform(0.7, 1.0, size=len(cores))

    population = _gaussian_bumps(xs, ys, cores, sigma_m=2500, weights=core_weights)
    population += rng.normal(0, 0.05 * population.max(), size=len(xs)).clip(min=0)

    poi_centers = cores + [(xmin + rng.uniform(0.2, 0.8) * span_x,
                             ymin + rng.uniform(0.2, 0.8) * span_y) for _ in range(3)]
    poi_weights = np.concatenate([core_weights, rng.uniform(0.3, 0.6, size=3)])
    poi_density = _gaussian_bumps(xs, ys, poi_centers, sigma_m=1500, weights=poi_weights)

    # synthetic substations: a handful of points scattered with a mild
    # bias toward the urban cores (mirrors the real claim that grid
    # capacity is denser near existing commercial hubs)
    n_sub = 12
    sub_idx = rng.choice(len(cores), size=n_sub)
    substations_x = np.array([cores[i][0] for i in sub_idx]) + rng.normal(0, 1800, n_sub)
    substations_y = np.array([cores[i][1] for i in sub_idx]) + rng.normal(0, 1800, n_sub)
    grid_dist = np.min(
        np.sqrt((xs[:, None] - substations_x[None, :]) ** 2 +
                (ys[:, None] - substations_y[None, :]) ** 2), axis=1
    )
    grid_proximity = 1.0 - _minmax(grid_dist)  # closer = higher suitability

    # synthetic existing charging stations, clustered in the single
    # dominant core -- mirrors the thesis's secondary hypothesis that
    # today's real stations are clustered in central commercial hubs
    n_existing = 15
    existing_x = cores[0][0] + rng.normal(0, 900, n_existing)
    existing_y = cores[0][1] + rng.normal(0, 900, n_existing)
    dist_to_existing = np.min(
        np.sqrt((xs[:, None] - existing_x[None, :]) ** 2 +
                (ys[:, None] - existing_y[None, :]) ** 2), axis=1
    )
    station_redundancy = _minmax(dist_to_existing)  # farther from existing = higher suitability

    # synthetic road network: random geometric graph over a sparser
    # sample of points, then betweenness centrality interpolated to the
    # candidate grid via nearest road node (a crude but real, computed
    # accessibility proxy -- not literally OSM, but real graph-theoretic
    # centrality, not a fabricated number)
    n_road_nodes = 220
    road_x = rng.uniform(xmin, xmax, n_road_nodes)
    road_y = rng.uniform(ymin, ymax, n_road_nodes)
    G = nx.Graph()
    coords = np.column_stack([road_x, road_y])
    for i in range(n_road_nodes):
        d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
        neighbors = np.argsort(d)[1:5]  # connect to 4 nearest -> plausible street-grid-ish graph
        for j in neighbors:
            G.add_edge(i, int(j), weight=d[j])
    centrality = nx.betweenness_centrality(G, weight="weight", normalized=True)
    centrality_vals = np.array([centrality[i] for i in range(n_road_nodes)])
    nearest_road_idx = np.argmin(
        (xs[:, None] - road_x[None, :]) ** 2 + (ys[:, None] - road_y[None, :]) ** 2, axis=1
    )
    road_centrality = _minmax(centrality_vals[nearest_road_idx])

    return {
        "population_raw": population,
        "poi_raw": poi_density,
        "criterion_layers": {
            "population_density": _minmax(population),
            "poi_density": _minmax(poi_density),
            "road_centrality": road_centrality,
            "grid_proximity": grid_proximity,
            "station_redundancy": station_redundancy,
        },
        "substations_xy": (substations_x, substations_y),
        "existing_stations_xy": (existing_x, existing_y),
        "road_nodes_xy": (road_x, road_y),
        "grid_dist_m": grid_dist,
    }


def _minmax(a):
    a = np.asarray(a, dtype=np.float64)
    rng = a.max() - a.min()
    if rng <= 1e-12:
        return np.zeros_like(a)
    return (a - a.min()) / rng

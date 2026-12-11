"""
real_data.py
------------
Builds the siting layers from the REAL files in data/raw (see
data/SOURCES.md), in the same shapes src/synthetic_data.py returns, so
that the rest of the pipeline runs unchanged.

*** Every layer here comes from real data. The Fuzzy AHP weights that
combine them are still PLACEHOLDERS (src/fuzzy_ahp.py), so nothing built
on these layers is a finding yet. Outputs carry DATA_TYPE below. ***

Study area: the municipalities of the three Kathmandu Valley districts
(Kathmandu, Lalitpur, Bhaktapur). The grid is laid over the box
geo_utils.STUDY_AREA_BBOX and only the cells inside one of those
municipalities are kept; everything is normalised over those cells.

How each layer is made (each choice is logged in docs/decisions.md and
can be changed):

  population_raw      WorldPop 2020 constrained, UN-adjusted, rescaled
                      so that each municipality's total equals its 2021
                      census population (Avi, 2026-10-14): the pixels
                      inside a municipality are all multiplied by
                      census / WorldPop sum, which keeps WorldPop's pattern
                      within the municipality. Each 3 arc-second pixel's
                      people are then spread evenly over its footprint and
                      summed into the grid cells they fall in.
  poi_raw             log(1 + n), where n is the number of EV-relevant OSM
                      features in the cell (the lists EV_RELEVANT_* below;
                      poi_count keeps n itself).
  road_centrality     approximate betweenness centrality of the motorable
                      road network (shortest paths by length from a seeded
                      sample of nodes), log-scaled; a cell takes the value
                      of the nearest road node within ROAD_SNAP_M, or 0.
  grid_proximity      straight-line distance to the nearest substation of
                      the compiled inventory (NEA's Kathmandu Grid Division
                      table located through OSM, plus unidentified OSM
                      substations; scripts/build_substation_inventory.py).
  station_redundancy  straight-line distance to the nearest existing
                      charging site of the compiled inventory (OSM plus
                      public directories; candidate records, not verified
                      on the ground; scripts/build_charger_inventory.py).
  zones               the study-area municipalities (OSM admin_level 7),
                      for the equity objective.
"""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from geo_utils import wgs84_to_utm45n, grid_over_bbox, STUDY_AREA_BBOX, STUDY_AREA_DISTRICTS

DATA_TYPE = "REAL data, PLACEHOLDER AHP weights"

RAW = Path("data/raw")
OSM = RAW / "osm_study_area"
FILES = dict(
    population=RAW / "worldpop" / "study_area_npl_ppp_2020_UNadj_constrained.csv",
    pois=OSM / "pois.csv",
    roads=OSM / "road_network.csv",
    substations=Path("data/compiled/substations.csv"),
    stations=Path("data/compiled/charger_sites.csv"),
    zones=OSM / "admin_boundaries_level7.geojson",
    districts=OSM / "admin_boundaries_level6.geojson",
    census=RAW / "census" / "Indv01_PopulationBySex.csv",
    census_match=Path("data/compiled/census_municipality_match.csv"),
)

# Which OSM features count as places an EV driver would stop at for long
# enough to charge, or that generate vehicle trips. Proposed by Claude from
# Avi's instruction ("only types relevant to EV"); edit freely. A feature
# counts once, however many of its tags match. Left out on purpose: street
# furniture (benches, toilets, drinking water, ATMs), places of worship,
# schools and kindergartens, small everyday shops (convenience, butcher,
# clothes, ...), and personal services (hairdresser, tailor, ...).
EV_RELEVANT_AMENITY = {
    "fuel", "parking", "car_wash", "car_rental", "vehicle_inspection", "taxi", "bus_station",   # vehicles
    "restaurant", "cafe", "fast_food", "food_court", "bar", "pub",                              # eating out
    "hospital", "clinic", "university", "college", "bank", "townhall",                           # services
    "cinema", "theatre", "marketplace", "events_venue", "conference_centre", "community_centre", "library",
}
# motorcycle and motorcycle_repair removed on 2026-11-05 (474 POIs): the
# study covers four-wheelers only (docs/decisions.md)
EV_RELEVANT_SHOP = {"mall", "supermarket", "department_store",                                   # large retail
                    "car", "car_repair", "car_parts", "tyres"}
EV_RELEVANT_TOURISM = {"hotel", "guest_house", "hostel", "motel", "attraction", "museum", "zoo", "theme_park"}
EV_RELEVANT_OFFICE_EXCLUDED = {"no", "vacant"}       # every other office=* value counts

WORLDPOP_PIXEL_DEG = 1.0 / 1200.0      # 3 arc-seconds
WORLDPOP_SUBDIVISIONS = 4              # each pixel is spread over 4 x 4 sub-points
ROAD_SNAP_M = 200.0
CENTRALITY_SOURCES = 200               # sampled shortest-path sources
CENTRALITY_SEED = 42
# Road classes a car or electric two-/three-wheeler can use. Tracks are
# kept: in the valley's outskirts they are often the only vehicle access.
MOTORABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
             "living_street", "service", "road", "track", "motorway_link", "trunk_link",
             "primary_link", "secondary_link", "tertiary_link"}
ZONE_ADMIN_LEVEL = 7                   # municipalities (metropolitan city, municipality, rural municipality)


def _minmax(a):
    a = np.asarray(a, dtype=np.float64)
    rng = a.max() - a.min()
    if rng <= 1e-12:
        return np.zeros_like(a)
    return (a - a.min()) / rng


def _read_csv(path):
    csv.field_size_limit(10 ** 9)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Grid:
    """The candidate grid as built by geo_utils.grid_over_bbox: row-major,
    row 0 at the top. Maps projected points to cell indices."""

    def __init__(self, xs, ys, bbox_utm, cell_size_m):
        self.xs, self.ys = xs, ys
        self.xmin, self.ymin, self.xmax, self.ymax = bbox_utm
        self.cell = float(cell_size_m)
        self.n_cols = int(np.ceil((self.xmax - self.xmin) / self.cell))
        self.n_rows = int(np.ceil((self.ymax - self.ymin) / self.cell))
        assert self.n_cols * self.n_rows == len(xs), "grid does not match the bounding box and cell size"

    def cell_index(self, x, y):
        """Cell index of each point, or -1 for points outside the grid."""
        col = np.floor((np.asarray(x) - self.xmin) / self.cell).astype(int)
        row = np.floor((self.ymax - np.asarray(y)) / self.cell).astype(int)
        inside = (col >= 0) & (col < self.n_cols) & (row >= 0) & (row < self.n_rows)
        return np.where(inside, row * self.n_cols + col, -1)

    def count(self, x, y, weights=None):
        idx = self.cell_index(x, y)
        keep = idx >= 0
        w = None if weights is None else np.asarray(weights)[keep]
        return np.bincount(idx[keep], weights=w, minlength=len(self.xs)).astype(float), int(keep.sum())


# ---------------------------------------------------------------- layers

def census_targets(municipalities):
    """Census 2021 population of each study-area municipality, through the
    hand-checked match table. Returns [(geometry, census total, name)].
    The census's INSTITUTIONAL rows (people in institutions, not assigned
    to a local level) are left out."""
    census = {(r["dist"], r["gapa"]): r for r in _read_csv(FILES["census"])}
    match = {r["osm_relation_id"]: r for r in _read_csv(FILES["census_match"])}
    out = []
    for m in municipalities:
        row = match[str(m["feature"]["properties"]["osm_id"])]
        c = census[(row["census_dist_code"], row["census_gapa_code"])]
        assert c["gapaname"] == row["census_name"], (c["gapaname"], row["census_name"])
        out.append((m["feature"]["geometry"], float(c["total"]), m["name"]))
    return out


def population_layer(grid, rescale_to=None):
    """rescale_to: None, or [(geometry, target total, name)] from
    census_targets(); the pixels whose centre lies inside each geometry are
    scaled to sum to its target. Pixels outside every geometry are left as
    they are (they fall outside the study area)."""
    rows = _read_csv(FILES["population"])
    lon = np.array([float(r["lon"]) for r in rows])
    lat = np.array([float(r["lat"]) for r in rows])
    pop = np.array([float(r["population"]) for r in rows])
    info = dict(source_cells=len(rows), source_total=float(pop.sum()))
    if rescale_to:
        px, py = wgs84_to_utm45n(lon, lat)
        pts = np.column_stack([px, py])
        done = np.zeros(len(pop), dtype=bool)
        per_zone = []
        for geometry, target, name in rescale_to:
            inside = _polygon_contains(geometry, pts) & ~done
            done |= inside
            before = float(pop[inside].sum())
            factor = target / before
            pop[inside] *= factor
            assert abs(pop[inside].sum() - target) <= 1e-6 * target, name
            per_zone.append(dict(name=name, worldpop=round(before, 1), census=target, factor=round(factor, 4)))
        info.update(rescaled_to="census 2021 by municipality", municipalities=per_zone,
                    worldpop_total_in_municipalities=float(sum(z["worldpop"] for z in per_zone)),
                    census_total=float(sum(z["census"] for z in per_zone)),
                    pixels_outside_every_municipality=int((~done).sum()))
    k = WORLDPOP_SUBDIVISIONS
    offsets = ((np.arange(k) + 0.5) / k - 0.5) * WORLDPOP_PIXEL_DEG
    dlon, dlat = np.meshgrid(offsets, offsets)
    sub_lon = (lon[:, None] + dlon.ravel()[None, :]).ravel()
    sub_lat = (lat[:, None] + dlat.ravel()[None, :]).ravel()
    sub_pop = np.repeat(pop / (k * k), k * k)
    x, y = wgs84_to_utm45n(sub_lon, sub_lat)
    layer, _ = grid.count(x, y, weights=sub_pop)
    info.update(after_rescaling_total=float(pop.sum()), on_grid_total=float(layer.sum()))
    return layer, info


def is_ev_relevant(row):
    return (row["amenity"] in EV_RELEVANT_AMENITY or row["shop"] in EV_RELEVANT_SHOP
            or row["tourism"] in EV_RELEVANT_TOURISM
            or (row["office"] != "" and row["office"] not in EV_RELEVANT_OFFICE_EXCLUDED))


def poi_layer(grid):
    """Number of EV-relevant features per cell (each OSM element once)."""
    rows = _read_csv(FILES["pois"])
    seen, lon, lat = set(), [], []
    by_group = dict(amenity=0, shop=0, tourism=0, office=0)
    for r in rows:
        key = (r["osm_type"], r["osm_id"])
        if key in seen or not is_ev_relevant(r):
            continue
        seen.add(key)
        lon.append(float(r["lon"]))
        lat.append(float(r["lat"]))
        if r["amenity"] in EV_RELEVANT_AMENITY:
            by_group["amenity"] += 1
        elif r["shop"] in EV_RELEVANT_SHOP:
            by_group["shop"] += 1
        elif r["tourism"] in EV_RELEVANT_TOURISM:
            by_group["tourism"] += 1
        else:
            by_group["office"] += 1
    x, y = wgs84_to_utm45n(np.array(lon), np.array(lat))
    layer, n_on_grid = grid.count(x, y)
    return layer, dict(features_in_file=len(rows), ev_relevant_features=len(seen),
                       ev_relevant_by_first_matching_tag=by_group, on_grid=n_on_grid)


def substations():
    """Substations of the compiled inventory that are marked for use
    (in service per NEA, or mapped in OSM). Each keeps how confidently it
    is located; some are only placed at the locality they are named after."""
    rows = [r for r in _read_csv(FILES["substations"]) if r["use_in_model"] == "yes"]
    x, y = wgs84_to_utm45n(np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows]))
    records = [dict(x=float(xi), y=float(yi), name=r["name"], nea_listed=r["nea_listed"] == "yes",
                    voltage_levels_kv=r["nea_voltage_levels_kv"],
                    capacity_mva=float(r["nea_capacity_mva"]) if r["nea_capacity_mva"] else None,
                    location_confidence=r["location_confidence"]) for r, xi, yi in zip(rows, x, y)]
    by_conf = {}
    for r in records:
        by_conf[r["location_confidence"]] = by_conf.get(r["location_confidence"], 0) + 1
    return records, dict(used=len(records), from_nea_table=sum(r["nea_listed"] for r in records),
                         osm_only=sum(not r["nea_listed"] for r in records), by_location_confidence=by_conf,
                         low_confidence_names=[r["name"] for r in records if r["location_confidence"] == "low"])


def existing_stations():
    """Existing charging sites of the compiled inventory. All are
    candidate records from public listings."""
    rows = _read_csv(FILES["stations"])
    x, y = wgs84_to_utm45n(np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows]))
    by_status = {}
    for r in rows:
        by_status[r["verification_status"]] = by_status.get(r["verification_status"], 0) + 1
    return x, y, dict(sites=len(rows), by_verification_status=by_status,
                      note="candidate records from public listings; none verified on the ground")


def road_graph():
    """Motorable road network as an undirected graph. Nodes are distinct
    polyline points (the files keep coordinates, not OSM node ids, so
    points with identical coordinates to 6 decimals are one node). One-way
    restrictions are not in the file and are ignored."""
    lat_parts, lon_parts, way_len = [], [], []
    n_ways = n_used = 0
    for r in _read_csv(FILES["roads"]):
        n_ways += 1
        if r["highway"] not in MOTORABLE:
            continue
        pts = [p.split(",") for p in r["polyline_lat_lon"].split(";")]
        if len(pts) < 2:
            continue
        n_used += 1
        lat_parts.append(np.array([float(p[0]) for p in pts]))
        lon_parts.append(np.array([float(p[1]) for p in pts]))
        way_len.append(len(pts))
    lat = np.concatenate(lat_parts)
    lon = np.concatenate(lon_parts)
    key = np.round(lat * 1e6).astype(np.int64) * 1_000_000_000 + np.round(lon * 1e6).astype(np.int64)
    uniq, first, node_of_point = np.unique(key, return_index=True, return_inverse=True)
    nx_, ny_ = wgs84_to_utm45n(lon[first], lat[first])
    # consecutive points of the same way are joined by an edge
    ends = np.cumsum(way_len)
    is_last = np.zeros(len(key), dtype=bool)
    is_last[ends - 1] = True
    a = node_of_point[:-1][~is_last[:-1]]
    b = node_of_point[1:][~is_last[:-1]]
    keep = a != b
    a, b = a[keep], b[keep]
    # the same pair of points can be joined by more than one way (overlapping
    # ways); keep each pair once, or the sparse matrix would add the lengths up
    n = len(uniq)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pair = np.unique(lo * n + hi)
    a, b = pair // n, pair % n
    length = np.sqrt((nx_[a] - nx_[b]) ** 2 + (ny_[a] - ny_[b]) ** 2)
    graph = sparse.coo_matrix((np.concatenate([length, length]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                              shape=(n, n)).tocsr()
    return graph, nx_, ny_, dict(ways_in_file=n_ways, motorable_ways=n_used, nodes=int(n),
                                 edges=int(len(a)), total_length_km=float(length.sum() / 1000))


def road_node_centrality(graph):
    """Approximate betweenness centrality: shortest-path trees (by length)
    from CENTRALITY_SOURCES randomly chosen nodes of the largest connected
    part of the network; a node's score is the number of sampled shortest
    paths that pass through it (Brandes' accumulation on each tree, ties
    between equally short paths broken by the solver). Nodes outside the
    largest part score 0."""
    n = graph.shape[0]
    n_comp, labels = connected_components(graph, directed=False)
    main = np.argmax(np.bincount(labels))
    in_main = np.where(labels == main)[0]
    rng = np.random.default_rng(CENTRALITY_SEED)
    sources = rng.choice(in_main, size=min(CENTRALITY_SOURCES, len(in_main)), replace=False)
    score = np.zeros(n)
    for s in sources:
        dist, pred = dijkstra(graph, directed=False, indices=int(s), return_predecessors=True)
        reached = np.where(np.isfinite(dist))[0]
        order = reached[np.argsort(-dist[reached])].tolist()      # farthest first
        pred_l = pred.tolist()
        delta = [0.0] * n
        for v in order:
            p = pred_l[v]
            if p >= 0:
                delta[p] += 1.0 + delta[v]
        d = np.array(delta)
        d[s] = 0.0
        score += d
    return score, dict(connected_parts=int(n_comp), nodes_in_largest_part=int(len(in_main)),
                       share_of_nodes_in_largest_part=float(len(in_main) / n), sampled_sources=int(len(sources)))


def road_centrality_layer(grid):
    graph, nx_, ny_, info = road_graph()
    score, cinfo = road_node_centrality(graph)
    dist, nearest = cKDTree(np.column_stack([nx_, ny_])).query(np.column_stack([grid.xs, grid.ys]))
    raw = np.where(dist <= ROAD_SNAP_M, np.log1p(score[nearest]), 0.0)
    info.update(cinfo)
    info.update(cells_with_a_road_within_snap_distance=int((dist <= ROAD_SNAP_M).sum()))
    return raw, (nx_, ny_), info


def _polygon_contains(geometry, pts):
    """Boolean mask: which projected points lie inside a GeoJSON
    MultiPolygon given in lon/lat (first ring of each polygon is the
    outline, the others are holes)."""
    inside = np.zeros(len(pts), dtype=bool)
    for polygon in geometry["coordinates"]:
        part = np.zeros(len(pts), dtype=bool)
        for k, ring in enumerate(polygon):
            ring = np.asarray(ring)
            rx, ry = wgs84_to_utm45n(ring[:, 0], ring[:, 1])
            hit = PolygonPath(np.column_stack([rx, ry])).contains_points(pts)
            part = hit if k == 0 else (part & ~hit)
        inside |= part
    return inside


def _centroid_utm(geometry):
    """Area centroid of the largest outline of a MultiPolygon, in UTM."""
    best = None
    for polygon in geometry["coordinates"]:
        ring = np.asarray(polygon[0])
        x, y = wgs84_to_utm45n(ring[:, 0], ring[:, 1])
        cross = x[:-1] * y[1:] - x[1:] * y[:-1]
        area = cross.sum() / 2.0
        if abs(area) < 1e-9:
            continue
        cx = ((x[:-1] + x[1:]) * cross).sum() / (6.0 * area)
        cy = ((y[:-1] + y[1:]) * cross).sum() / (6.0 * area)
        if best is None or abs(area) > best[0]:
            best = (abs(area), cx, cy)
    return best


def study_area_municipalities():
    """The municipalities whose outline centroid lies in one of the
    STUDY_AREA_DISTRICTS, in OSM id order: [dict(feature, name, district,
    area_m2)]."""
    with open(FILES["districts"], encoding="utf-8") as f:
        districts = [ft for ft in json.load(f)["features"]
                     if (ft["properties"]["name_en"] or ft["properties"]["name"]) in STUDY_AREA_DISTRICTS]
    assert len(districts) == len(STUDY_AREA_DISTRICTS), "study-area districts not all found in the boundary file"
    with open(FILES["zones"], encoding="utf-8") as f:
        features = json.load(f)["features"]
    out = []
    for feat in sorted(features, key=lambda ft: ft["properties"]["osm_id"]):
        c = _centroid_utm(feat["geometry"])
        if c is None:
            continue
        area_m2, cx, cy = c
        for d in districts:
            if _polygon_contains(d["geometry"], np.array([[cx, cy]]))[0]:
                out.append(dict(feature=feat, name=feat["properties"]["name_en"] or feat["properties"]["name"],
                                district=d["properties"]["name_en"] or d["properties"]["name"], area_m2=area_m2))
                break
    return out, len(features)


def zones(grid):
    """Study-area municipality of every cell.

    A municipality belongs to the study area if the centroid of its
    outline lies inside one of the STUDY_AREA_DISTRICTS polygons (OSM has
    no direct municipality-to-district link in these files). Returns
    (zone_id per cell, -1 for cells outside the study area; zone names;
    info). Zones are numbered in OSM id order."""
    municipalities, n_in_file = study_area_municipalities()
    pts = np.column_stack([grid.xs, grid.ys])
    assigned = np.full(len(grid.xs), -1, dtype=int)
    names, records = [], []
    for m in municipalities:
        feat, name, district, area_m2 = m["feature"], m["name"], m["district"], m["area_m2"]
        inside = _polygon_contains(feat["geometry"], pts) & (assigned < 0)
        if not inside.any():
            continue
        assigned[inside] = len(names)
        names.append(name)
        records.append(dict(name=name, district=district, osm_relation_id=feat["properties"]["osm_id"],
                            outline_area_km2=round(area_m2 / 1e6, 2),
                            area_on_grid_km2=round(float(inside.sum()) * grid.cell ** 2 / 1e6, 2)))
    return assigned, names, dict(admin_level=ZONE_ADMIN_LEVEL, districts=list(STUDY_AREA_DISTRICTS),
                                 municipalities_in_file=n_in_file, municipalities_in_study_area=len(names),
                                 municipalities=records, grid_cells_in_box=int(len(grid.xs)),
                                 grid_cells_in_study_area=int((assigned >= 0).sum()))


def generate_candidate_sites(cell_size_m):
    """Regular grid over the study-area box (the loader later keeps only
    the cells inside the study-area municipalities)."""
    south, west, north, east = STUDY_AREA_BBOX
    x, y = wgs84_to_utm45n(np.array([west, east]), np.array([south, north]))
    bbox = (x.min(), y.min(), x.max(), y.max())
    xs, ys, _, _ = grid_over_bbox(*bbox, cell_size_m)
    return xs, ys, bbox


# ---------------------------------------------------------------- everything together

def load_real_layers(cell_size_m):
    """Returns (xs, ys, layers) for the cells of the study area. `layers`
    has the same keys as synthetic_data.generate_synthetic_layers(), plus
    zone_id / n_zones / zone_names, poi_count, and an `info` dict of
    provenance and counts for the run summary."""
    xs_all, ys_all, bbox_utm = generate_candidate_sites(cell_size_m)
    grid = Grid(xs_all, ys_all, bbox_utm, cell_size_m)
    info = {"files": {k: str(v).replace("\\", "/") for k, v in FILES.items()},
            "study_area_bbox_south_west_north_east": list(STUDY_AREA_BBOX)}

    zone_all, zone_names, info["zones"] = zones(grid)
    keep = zone_all >= 0                         # the study area: cells inside a study-area municipality
    xs, ys = xs_all[keep], ys_all[keep]
    pts = np.column_stack([xs, ys])

    rescale = None
    if "census" in FILES and Path(FILES["census"]).exists():
        rescale = census_targets(study_area_municipalities()[0])
        assert len(rescale) == len(zone_names), "every study-area municipality needs a census figure"
    population, info["population"] = population_layer(grid, rescale_to=rescale)
    info["population"]["in_study_area_total"] = float(population[keep].sum())
    population = population[keep]

    poi_count, info["poi"] = poi_layer(grid)
    info["poi"]["in_study_area"] = int(poi_count[keep].sum())
    poi_count = poi_count[keep]
    poi = np.log1p(poi_count)                    # log(1 + n): a few very dense cells no longer flatten the rest

    subs, info["substations"] = substations()
    sub_x = np.array([m["x"] for m in subs])
    sub_y = np.array([m["y"] for m in subs])
    grid_dist, _ = cKDTree(np.column_stack([sub_x, sub_y])).query(pts)

    st_x, st_y, info["existing_stations"] = existing_stations()
    dist_to_station, _ = cKDTree(np.column_stack([st_x, st_y])).query(pts)

    road_all, road_nodes_xy, info["roads"] = road_centrality_layer(grid)
    road_raw = road_all[keep]
    info["roads"]["study_area_cells_with_a_road_within_snap_distance"] = int((road_raw > 0).sum())

    return xs, ys, {
        "population_raw": population,
        "poi_raw": poi,
        "poi_count": poi_count,
        "criterion_layers": {
            "population_density": _minmax(population),
            "poi_density": _minmax(poi),
            "road_centrality": _minmax(road_raw),
            "grid_proximity": 1.0 - _minmax(grid_dist),          # closer = more suitable
            "station_redundancy": _minmax(dist_to_station),     # farther from existing = more suitable
        },
        "substations_xy": (sub_x, sub_y),
        "substation_records": subs,
        "existing_stations_xy": (st_x, st_y),
        "road_nodes_xy": road_nodes_xy,
        "grid_dist_m": grid_dist,
        "zone_id": zone_all[keep],
        "n_zones": len(zone_names),
        "zone_names": zone_names,
        "info": info,
    }


def sanity_report(layers, xs, ys, demand, eligible_idx, out_dir):
    """Value ranges of every layer, zone demand, and a map of each layer.
    Returns the numbers as a dict and writes real_data_layers.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def stats(a):
        a = np.asarray(a, dtype=float)
        return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), median=float(np.median(a)),
                    share_of_cells_zero=float((a == 0).mean()))

    zone_id, n_zones = layers["zone_id"], layers["n_zones"]
    in_zone = zone_id >= 0
    zone_demand = np.bincount(zone_id[in_zone], weights=demand[in_zone], minlength=n_zones)
    zone_cells = np.bincount(zone_id[in_zone], minlength=n_zones)
    zone_elig = np.bincount(zone_id[eligible_idx][zone_id[eligible_idx] >= 0], minlength=n_zones)
    report = {
        "data_type": DATA_TYPE,
        "raw_layers": {"population_per_cell": stats(layers["population_raw"]),
                       "ev_relevant_pois_per_cell": stats(layers["poi_count"]),
                       "distance_to_substation_m": stats(layers["grid_dist_m"])},
        "criterion_layers_0_to_1": {k: stats(v) for k, v in layers["criterion_layers"].items()},
        "n_cells": int(len(xs)),
        "n_eligible_sites": int(len(eligible_idx)),
        "zones": {"n_zones": int(n_zones), "zones_with_zero_demand": int((zone_demand <= 0).sum()),
                  "zones_with_no_eligible_site": int((zone_elig == 0).sum()),
                  "zones_without_eligible_site": [layers["zone_names"][z] for z in range(n_zones)
                                                  if zone_elig[z] == 0],
                  "per_zone": [dict(name=layers["zone_names"][z], cells=int(zone_cells[z]),
                                    eligible_sites=int(zone_elig[z]),
                                    share_of_demand=float(zone_demand[z] / demand.sum()))
                               for z in range(n_zones)]},
    }

    panels = [("population per cell (WorldPop, UN-adjusted)", layers["population_raw"], "viridis"),
              ("EV-relevant POIs per cell, log(1 + n)", layers["poi_raw"], "viridis"),
              ("road centrality (0-1)", layers["criterion_layers"]["road_centrality"], "viridis"),
              ("substation proximity (0-1)", layers["criterion_layers"]["grid_proximity"], "viridis"),
              ("distance from existing stations (0-1)", layers["criterion_layers"]["station_redundancy"], "viridis"),
              ("demand surface", demand, "magma"),
              ("study-area municipalities (equity zones)", np.where(in_zone, zone_id, np.nan), "tab20"),
              ("eligible sites", np.isin(np.arange(len(xs)), eligible_idx).astype(float), "Greys")]
    size = max(0.3, 2200.0 / np.sqrt(len(xs)) / 6)
    fig, axes = plt.subplots(2, 4, figsize=(20, 12.5), sharex=True, sharey=True)
    for ax, (title, values, cmap) in zip(axes.ravel(), panels):
        v = np.asarray(values, dtype=float)
        vmax = np.nanpercentile(v, 99.5) if cmap in ("viridis", "magma") and np.nanmax(v) > 0 else None
        sc = ax.scatter(xs, ys, c=v, cmap=cmap, s=size, marker="s", vmax=vmax, linewidths=0)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        plt.colorbar(sc, ax=ax, shrink=0.7)
    sx, sy = layers["substations_xy"]
    axes[0, 3].scatter(sx, sy, c="red", s=30, marker="^", edgecolor="black", linewidth=0.4)
    ex, ey = layers["existing_stations_xy"]
    axes[1, 0].scatter(ex, ey, c="red", s=40, marker="x")
    fig.suptitle(f"Siting layers on the grid ({DATA_TYPE}); colour scales capped at the 99.5th percentile")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/real_data_layers.png", dpi=130)
    plt.close(fig)
    return report

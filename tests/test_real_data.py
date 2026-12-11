"""
Tests for src/real_data.py on small SYNTHETIC fixtures (tests/fixtures/)
that mimic the real file formats.

Run with either:
    python tests/test_real_data.py
    pytest tests/
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import real_data  # noqa: E402
import siting_problem  # noqa: E402
from geo_utils import wgs84_to_utm45n  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
real_data.FILES = dict(
    population=FIX / "population.csv", pois=FIX / "pois.csv", roads=FIX / "road_network.csv",
    substations=FIX / "substations.csv", stations=FIX / "charger_sites.csv",
    zones=FIX / "admin_boundaries_level7.geojson", districts=FIX / "admin_boundaries_level6.geojson")
# the fixture "study area": one district, in a box of about 1 km
real_data.STUDY_AREA_BBOX = (27.700, 85.300, 27.708, 85.310)       # south, west, north, east
real_data.STUDY_AREA_DISTRICTS = ("Fixture District",)

CELL = 200.0


def make_grid():
    xs, ys, bbox = real_data.generate_candidate_sites(CELL)
    return real_data.Grid(xs, ys, bbox, CELL)


def cell_of(grid, lon, lat):
    x, y = wgs84_to_utm45n(np.array([lon]), np.array([lat]))
    return int(grid.cell_index(x, y)[0])


def easting(lon):
    return wgs84_to_utm45n(np.array([lon]), np.array([27.704]))[0][0]


def test_population_is_conserved_and_placed():
    grid = make_grid()
    layer, info = real_data.population_layer(grid)
    assert abs(layer.sum() - 375.5) < 1e-6            # all four pixels lie inside the grid
    assert abs(info["source_total"] - 375.5) < 1e-6
    assert layer[cell_of(grid, 85.306, 27.705)] > 0   # the 200-person pixel is where its centre is
    assert layer.max() <= 200.0


def test_population_rescaled_to_a_target_keeps_the_pattern():
    grid = make_grid()
    plain, _ = real_data.population_layer(grid)
    rows = real_data._read_csv(real_data.FILES["population"])
    lon = np.array([float(r["lon"]) for r in rows])
    lat = np.array([float(r["lat"]) for r in rows])
    pad = 0.01
    box = [[lon.min() - pad, lat.min() - pad], [lon.max() + pad, lat.min() - pad],
           [lon.max() + pad, lat.max() + pad], [lon.min() - pad, lat.max() + pad], [lon.min() - pad, lat.min() - pad]]
    geometry = {"type": "MultiPolygon", "coordinates": [[box]]}
    target = 3.0 * sum(float(r["population"]) for r in rows)
    layer, info = real_data.population_layer(grid, rescale_to=[(geometry, target, "box")])
    assert abs(info["after_rescaling_total"] - target) < 1e-6 * target
    assert np.allclose(layer, 3.0 * plain)                      # same pattern, scaled


def test_only_ev_relevant_pois_are_counted_and_only_once():
    grid = make_grid()
    layer, info = real_data.poi_layer(grid)
    assert info["features_in_file"] == 10
    # counted: cafe, bank, college(+books), hotel, office, supermarket (way 1), cafe outside the grid = 7
    # not counted: convenience shop, bench, place of worship
    assert info["ev_relevant_features"] == 7
    assert info["on_grid"] == 6 and layer.sum() == 6
    assert info["ev_relevant_by_first_matching_tag"] == dict(amenity=4, shop=1, tourism=1, office=1)
    assert layer[cell_of(grid, 85.3020, 27.7020)] == 2            # cafe and bank share a cell
    assert real_data.is_ev_relevant(dict(amenity="fuel", shop="", tourism="", office=""))
    assert not real_data.is_ev_relevant(dict(amenity="bench", shop="clothes", tourism="artwork", office=""))


def test_substation_inventory_is_filtered_and_described():
    records, info = real_data.substations()
    assert info["used"] == 3                                   # the one not in service is left out
    assert info["from_nea_table"] == 2 and info["osm_only"] == 1
    assert info["by_location_confidence"] == {"high": 2, "low": 1}
    assert info["low_confidence_names"] == ["Fixture B"]
    assert [r["capacity_mva"] for r in records] == [60.0, 90.0, None]


def test_charger_inventory_is_read_with_its_verification_status():
    x, y, info = real_data.existing_stations()
    assert len(x) == 2 and info["sites"] == 2
    assert info["by_verification_status"] == {"confirmed by 2+ sources": 1, "single source": 1}


def test_road_graph_and_centrality():
    graph, nx_, ny_, info = real_data.road_graph()
    assert info["ways_in_file"] == 5 and info["motorable_ways"] == 4      # the footway is left out
    assert info["nodes"] == 9                                              # the junction is shared by three ways
    score, cinfo = real_data.road_node_centrality(graph)
    assert cinfo["connected_parts"] == 2                                   # the service road is on its own
    assert cinfo["nodes_in_largest_part"] == 7
    jx, jy = wgs84_to_utm45n(np.array([85.305]), np.array([27.702]))
    junction = int(np.argmin((nx_ - jx) ** 2 + (ny_ - jy) ** 2))
    assert score[junction] == score.max() > 0                              # every path between branches passes it
    isolated = np.argsort(ny_)[-2:]                                        # the two northernmost nodes
    assert np.all(score[isolated] == 0)


def test_zones_keep_only_municipalities_of_the_study_districts():
    grid = make_grid()
    zone_id, names, info = real_data.zones(grid)
    assert names == ["Fixture West", "Fixture East"]          # by OSM id; the third lies in another district
    assert info["municipalities_in_file"] == 3 and info["municipalities_in_study_area"] == 2
    assert np.all(zone_id[grid.xs < easting(85.305) - 30] == 0)
    assert np.all(zone_id[(grid.xs > easting(85.305) + 30) & (grid.xs < easting(85.3075) - 30)] == 1)
    assert np.all(zone_id[grid.xs > easting(85.3075) + 30] == -1)
    assert info["grid_cells_in_study_area"] == int((zone_id >= 0).sum()) < len(grid.xs)


def test_cells_outside_every_zone_are_left_out_of_the_gini():
    demand = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
    covered = np.array([True, False, True, True, False])
    zone_id = np.array([0, 0, 1, 1, -1])
    g = siting_problem.zone_coverage_gini(demand, covered, zone_id, 2)
    assert abs(g - siting_problem.gini(np.array([0.5, 1.0]))) < 1e-12


def test_full_loader_returns_only_study_area_cells():
    grid = make_grid()
    xs, ys, layers = real_data.load_real_layers(CELL)
    n = len(xs)
    assert 0 < n < len(grid.xs)                               # the strip in the other district is dropped
    assert np.all(layers["zone_id"] >= 0) and layers["n_zones"] == 2
    for name in ("population_density", "poi_density", "road_centrality", "grid_proximity", "station_redundancy"):
        v = layers["criterion_layers"][name]
        assert v.shape == (n,) and v.min() >= 0.0 and v.max() <= 1.0
    assert layers["grid_dist_m"].shape == (n,) and len(layers["existing_stations_xy"][0]) == 2
    assert np.allclose(layers["poi_raw"], np.log1p(layers["poi_count"]))      # log(1 + n)
    assert layers["poi_count"].sum() == layers["info"]["poi"]["in_study_area"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok    {t.__name__}")
    print(f"{len(tests)} tests passed (SYNTHETIC fixtures)")

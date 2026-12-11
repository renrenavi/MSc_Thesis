"""
fetch_osm_study_area.py
-----------------------
REAL data-collection script. Extracts every OpenStreetMap layer the
pipeline uses, for the whole study area, from the Geofabrik Nepal extract
(scripts/fetch_osm_geofabrik.py downloads it; run that first).

Study area: the box geo_utils.STUDY_AREA_BBOX, which encloses the three
Kathmandu Valley districts. It is larger than the rectangle the earlier
Overpass files in data/raw/osm/ were fetched for, so all layers are
extracted again here, from one file with one timestamp.

Written to data/raw/osm_study_area/ :

  pois.csv                       osm_type, osm_id, lat, lon, amenity, shop,
                                 tourism, office, name -- every node or way
                                 with an amenity, shop, tourism or office tag
  power_substations.csv          osm_type, osm_id, lat, lon, name, voltage
                                 (power=substation)
  existing_charging_stations.csv osm_type, osm_id, lat, lon, name, operator,
                                 capacity (amenity=charging_station)
  road_network.csv               way_id, highway, building, polyline_lat_lon
  building_footprints.csv        same columns (large; not kept in git)
  admin_boundaries_level<N>.geojson   districts (6), municipalities (7),
                                 wards (9) overlapping the box, unclipped

Rules, the same for every layer:
  - a node is taken if it lies in the box; a way if at least one of its
    nodes does. A way's point position is the centre of its bounding box
    (what Overpass calls `out center`).
  - nothing is cleaned, merged or filtered here. Choosing which POI types
    count, merging duplicate substations and so on happens in
    src/real_data.py, where it is documented.
  - relations are not read, except for the administrative boundaries.

Existing output files are never overwritten: delete a file to re-create it.

Usage:
    pip install osmium
    python scripts/fetch_osm_study_area.py
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import osmium

sys.path.insert(0, "src")
from geo_utils import STUDY_AREA_BBOX  # noqa: E402

BBOX = STUDY_AREA_BBOX
OUT_DIR = Path("data/raw/osm_study_area")
PBF_PATH = Path("data/raw/osm/geofabrik/nepal-latest.osm.pbf")

POI_KEYS = ("amenity", "shop", "tourism", "office")
TABLES = {
    "pois": ["osm_type", "osm_id", "lat", "lon", "amenity", "shop", "tourism", "office", "name"],
    "power_substations": ["osm_type", "osm_id", "lat", "lon", "name", "voltage"],
    "existing_charging_stations": ["osm_type", "osm_id", "lat", "lon", "name", "operator", "capacity"],
    "road_network": ["way_id", "highway", "building", "polyline_lat_lon"],
    "building_footprints": ["way_id", "highway", "building", "polyline_lat_lon"],
}
ADMIN_LEVELS = ("6", "7", "9")


def _point_rows(osm_type, osm_id, lat, lon, tags):
    """Which point tables this element belongs in, with its row for each."""
    out = {}
    if any(k in tags for k in POI_KEYS):
        out["pois"] = [osm_type, osm_id, f"{lat:.7f}", f"{lon:.7f}"] + [tags.get(k, "") for k in POI_KEYS] + \
                      [tags.get("name", "")]
    if tags.get("power") == "substation":
        out["power_substations"] = [osm_type, osm_id, f"{lat:.7f}", f"{lon:.7f}", tags.get("name", ""),
                                    tags.get("voltage", "")]
    if tags.get("amenity") == "charging_station":
        out["existing_charging_stations"] = [osm_type, osm_id, f"{lat:.7f}", f"{lon:.7f}", tags.get("name", ""),
                                             tags.get("operator", ""), tags.get("capacity", "")]
    return out


def extract_points_and_ways(todo):
    s, w, n, e = BBOX
    tmp = {name: (OUT_DIR / f"{name}.csv").with_name(f"{name}.csv.tmp") for name in todo}
    files = {name: open(path, "w", newline="", encoding="utf-8") for name, path in tmp.items()}
    counts = defaultdict(int)
    missing = 0
    try:
        writers = {}
        for name, f in files.items():
            writers[name] = csv.writer(f)
            writers[name].writerow(TABLES[name])
        processor = (osmium.FileProcessor(str(PBF_PATH))
                     .with_locations()
                     .with_filter(osmium.filter.KeyFilter("highway", "building", "power", *POI_KEYS)))
        for obj in processor:
            if obj.is_node():
                loc = obj.location
                if not loc.valid() or not (s <= loc.lat <= n and w <= loc.lon <= e):
                    continue
                tags = {t.k: t.v for t in obj.tags}
                for name, row in _point_rows("node", obj.id, loc.lat, loc.lon, tags).items():
                    if name in writers:
                        writers[name].writerow(row)
                        counts[name] += 1
            elif obj.is_way():
                points, inside = [], False
                for node in obj.nodes:
                    loc = node.location
                    if not loc.valid():
                        missing += 1
                        continue
                    points.append((loc.lat, loc.lon))
                    if s <= loc.lat <= n and w <= loc.lon <= e:
                        inside = True
                if not inside:
                    continue
                tags = {t.k: t.v for t in obj.tags}
                lats = [p[0] for p in points]
                lons = [p[1] for p in points]
                centre = ((min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2)
                for name, row in _point_rows("way", obj.id, centre[0], centre[1], tags).items():
                    if name in writers:
                        writers[name].writerow(row)
                        counts[name] += 1
                polyline = None
                for key, name in (("highway", "road_network"), ("building", "building_footprints")):
                    if key in tags and name in writers:
                        polyline = polyline or ";".join(f"{la:.6f},{lo:.6f}" for la, lo in points)
                        writers[name].writerow([obj.id, tags.get("highway", ""), tags.get("building", ""), polyline])
                        counts[name] += 1
    except BaseException:
        for f in files.values():
            f.close()
        for path in tmp.values():
            path.unlink(missing_ok=True)
        raise
    for f in files.values():
        f.close()
    if missing:
        print(f"  [!] {missing} node references had no coordinates and were left out")
    for name in todo:
        final = OUT_DIR / f"{name}.csv"
        # an empty table would be skipped on a rerun, so it is not written
        if counts[name] == 0:
            tmp[name].unlink(missing_ok=True)
            print(f"  [!] {name}: nothing found in the box; file not written")
            continue
        os.replace(tmp[name], final)
        print(f"  -> {final}: {counts[name]} rows")


def extract_boundaries(header):
    todo = [lv for lv in ADMIN_LEVELS if not (OUT_DIR / f"admin_boundaries_level{lv}.geojson").exists()]
    for lv in ADMIN_LEVELS:
        if lv not in todo:
            print(f"Skipping admin_boundaries_level{lv} (already there)")
    if not todo:
        return
    s, w, n, e = BBOX
    factory = osmium.geom.GeoJSONFactory()
    by_level = defaultdict(list)
    n_bad = 0
    processor = (osmium.FileProcessor(str(PBF_PATH)).with_areas()
                 .with_filter(osmium.filter.TagFilter(("boundary", "administrative"))))
    for obj in processor:
        if not obj.is_area():
            continue
        tags = {t.k: t.v for t in obj.tags}
        level = tags.get("admin_level", "")
        if level not in todo:
            continue
        try:
            geometry = json.loads(factory.create_multipolygon(obj))
        except Exception:
            n_bad += 1
            continue
        lats = [pt[1] for poly in geometry["coordinates"] for ring in poly for pt in ring]
        lons = [pt[0] for poly in geometry["coordinates"] for ring in poly for pt in ring]
        if max(lats) < s or min(lats) > n or max(lons) < w or min(lons) > e:
            continue
        by_level[level].append({"type": "Feature", "properties": {
            "osm_id": obj.orig_id(), "osm_type": "way" if obj.from_way() else "relation",
            "admin_level": level, "name": tags.get("name", ""), "name_en": tags.get("name:en", ""),
            "name_ne": tags.get("name:ne", ""),
            "envelope_south_west_north_east": [min(lats), min(lons), max(lats), max(lons)]}, "geometry": geometry})
    if n_bad:
        print(f"  [!] {n_bad} administrative areas at these levels (anywhere in Nepal) had invalid geometry and were skipped")
    for level in todo:
        features = sorted(by_level[level], key=lambda ft: ft["properties"]["osm_id"])
        if not features:
            print(f"  [!] admin_level {level}: nothing overlaps the box; file not written")
            continue
        path = OUT_DIR / f"admin_boundaries_level{level}.geojson"
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection",
                           "source": "OpenStreetMap contributors (ODbL), via the Geofabrik Nepal extract",
                           "osm_data_timestamp": header.get("osmosis_replication_timestamp", "unknown"),
                           "features": features}, f, ensure_ascii=False)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"  -> {path}: {len(features)} areas")


def main():
    if not PBF_PATH.exists():
        sys.exit(f"{PBF_PATH} not found: run scripts/fetch_osm_geofabrik.py first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Study-area bbox (south, west, north, east): {BBOX}")
    print("Access date/time (record this in data/SOURCES.md):",
          time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    header = osmium.io.Reader(str(PBF_PATH)).header()
    print("Extract timestamp (OSM data as of):", header.get("osmosis_replication_timestamp", "unknown"))

    todo = [name for name in TABLES if not (OUT_DIR / f"{name}.csv").exists()]
    for name in TABLES:
        if name not in todo:
            print(f"Skipping {name} (already there)")
    if todo:
        extract_points_and_ways(todo)
    extract_boundaries(header)
    print("\nDone. Source: OpenStreetMap contributors (ODbL), via the Geofabrik Nepal extract.")


if __name__ == "__main__":
    main()

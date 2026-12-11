"""
fetch_osm_geofabrik.py
----------------------
REAL data-collection script. Fallback for the two large layers of
fetch_osm_data.py (road_network, building_footprints) when the public
Overpass API will not answer: it reads the same OpenStreetMap data from
Geofabrik's daily Nepal extract instead.

  1. Downloads https://download.geofabrik.de/asia/nepal-latest.osm.pbf
     (about 400 MB) to data/raw/osm/geofabrik/, unless already there.
  2. Reads every way tagged highway=* or building=* and keeps those with
     at least one node inside the Kathmandu Valley bounding box.
  3. Writes data/raw/osm/road_network.csv and building_footprints.csv with
     exactly the columns fetch_osm_data.py writes:
         way_id, highway, building, polyline_lat_lon
     where the polyline is "lat,lon;lat,lon;..." with 6 decimals, covering
     the whole way (including any nodes outside the box), as Overpass's
     `out geom` does.

Differences from the Overpass route, for the record:
  - the data are as of the extract's timestamp (printed below), not the
    moment of the query;
  - a way is selected if one of its nodes is inside the box. A way that
    crosses the box without having a node in it is not selected.

Existing output files are never overwritten: delete a file to re-create it.

Usage:
    pip install osmium
    python scripts/fetch_osm_geofabrik.py
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import osmium

URL = "https://download.geofabrik.de/asia/nepal-latest.osm.pbf"
USER_AGENT = "kathmandu-ev-siting-thesis/1.0 (academic research)"

# Kathmandu Valley bounding box: south, west, north, east (same as fetch_osm_data.py)
BBOX = (27.60, 85.22, 27.80, 85.53)

OUT_DIR = Path("data/raw/osm")
PBF_DIR = OUT_DIR / "geofabrik"
PBF_PATH = PBF_DIR / "nepal-latest.osm.pbf"

LAYERS = {"highway": "road_network", "building": "building_footprints"}


def download():
    if PBF_PATH.exists():
        print(f"{PBF_PATH} already downloaded, skipping.")
        return
    PBF_DIR.mkdir(parents=True, exist_ok=True)
    part = PBF_PATH.with_name(PBF_PATH.name + ".part")
    print(f"Downloading {URL} ...")
    try:
        # curl: resumes are not attempted; a failed download leaves nothing behind
        result = subprocess.run(["curl", "-L", "-s", "-S", "--fail", "-A", USER_AGENT,
                                 "-o", str(part), "-w", "%{url_effective} %{size_download}", URL],
                                capture_output=True, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"curl exited {result.returncode}: {result.stderr.strip()}")
        print(f"  fetched {result.stdout.strip()} bytes")
        os.replace(part, PBF_PATH)
    finally:
        part.unlink(missing_ok=True)


def extract():
    todo = {key: OUT_DIR / f"{name}.csv" for key, name in LAYERS.items()
            if not (OUT_DIR / f"{name}.csv").exists()}
    for key, name in LAYERS.items():
        if key not in todo:
            print(f"Skipping {name} (already at {OUT_DIR / (name + '.csv')})")
    if not todo:
        return

    header = osmium.io.Reader(str(PBF_PATH)).header()
    print("Extract timestamp (OSM data as of):", header.get("osmosis_replication_timestamp", "unknown"))

    s, w, n, e = BBOX
    tmp_paths = {key: path.with_name(path.name + ".tmp") for key, path in todo.items()}
    files = {key: open(tmp, "w", newline="", encoding="utf-8") for key, tmp in tmp_paths.items()}
    counts = {key: 0 for key in todo}
    missing_nodes = 0
    n_ways = 0
    try:
        writers = {}
        for key, f in files.items():
            writers[key] = csv.DictWriter(f, fieldnames=["way_id", "highway", "building", "polyline_lat_lon"])
            writers[key].writeheader()

        processor = (osmium.FileProcessor(str(PBF_PATH))
                     .with_locations()
                     .with_filter(osmium.filter.KeyFilter(*LAYERS)))
        for obj in processor:
            if not obj.is_way():
                continue
            n_ways += 1
            tags = obj.tags
            wanted = [key for key in todo if key in tags]
            if not wanted:
                continue
            inside = False
            points = []
            for node in obj.nodes:
                loc = node.location
                if not loc.valid():
                    missing_nodes += 1
                    continue
                lat, lon = loc.lat, loc.lon
                if s <= lat <= n and w <= lon <= e:
                    inside = True
                points.append((lat, lon))
            if not inside:
                continue
            row = {"way_id": obj.id,
                   "highway": tags.get("highway", ""),
                   "building": tags.get("building", ""),
                   "polyline_lat_lon": ";".join(f"{lat:.6f},{lon:.6f}" for lat, lon in points)}
            for key in wanted:
                writers[key].writerow(row)
                counts[key] += 1
    except BaseException:
        for f in files.values():
            f.close()
        for tmp in tmp_paths.values():
            tmp.unlink(missing_ok=True)
        raise
    for f in files.values():
        f.close()

    print(f"Read {n_ways} highway/building ways in the whole extract.")
    if missing_nodes:
        print(f"  [!] {missing_nodes} node references had no coordinates and were left out of polylines")
    for key, path in todo.items():
        # never leave an empty file behind: it would be skipped on a rerun
        if counts[key] == 0:
            tmp_paths[key].unlink(missing_ok=True)
            raise RuntimeError(f"{LAYERS[key]}: no ways found in the bounding box; not writing {path}")
        os.replace(tmp_paths[key], path)
        print(f"  -> {path}: {counts[key]} features")


if __name__ == "__main__":
    print(f"Kathmandu Valley bbox: {BBOX}")
    print("Access date/time (record this in data/SOURCES.md):",
          time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    download()
    extract()
    print("\nDone. Source: OpenStreetMap contributors (ODbL), via the Geofabrik Nepal extract.")
    sys.exit(0)

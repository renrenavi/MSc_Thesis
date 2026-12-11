"""
fetch_admin_boundaries.py
-------------------------
REAL data-collection script. Extracts administrative boundaries for the
Kathmandu Valley from the Geofabrik Nepal OSM extract that
fetch_osm_geofabrik.py downloads (run that first).

Every OSM area tagged boundary=administrative whose outline overlaps the
valley bounding box is written, one GeoJSON file per admin_level:

    data/raw/osm/admin_boundaries_level<N>.geojson

Each feature keeps the OSM id, the element type it came from (relation or
way), its name tags and admin_level, and the unmodified multipolygon
geometry (WGS84 lon/lat). Nothing is simplified or clipped.

The script also prints how many units each level has, so that the level
used for the equity zones can be chosen and documented.

Existing output files are never overwritten: delete a file to re-create it.

Usage:
    python scripts/fetch_admin_boundaries.py
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import osmium

# Kathmandu Valley bounding box: south, west, north, east (same as the other fetch scripts)
BBOX = (27.60, 85.22, 27.80, 85.53)

OUT_DIR = Path("data/raw/osm")
PBF_PATH = OUT_DIR / "geofabrik" / "nepal-latest.osm.pbf"


def _envelope(geometry):
    lons, lats = [], []
    for polygon in geometry["coordinates"]:
        for ring in polygon:
            for lon, lat in ring:
                lons.append(lon)
                lats.append(lat)
    return min(lats), min(lons), max(lats), max(lons)


def main():
    if not PBF_PATH.exists():
        sys.exit(f"{PBF_PATH} not found: run scripts/fetch_osm_geofabrik.py first.")
    print(f"Kathmandu Valley bbox: {BBOX}")
    print("Access date/time (record this in data/SOURCES.md):",
          time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    header = osmium.io.Reader(str(PBF_PATH)).header()
    print("Extract timestamp (OSM data as of):", header.get("osmosis_replication_timestamp", "unknown"))

    s, w, n, e = BBOX
    factory = osmium.geom.GeoJSONFactory()
    by_level = defaultdict(list)
    n_areas = n_bad = 0
    processor = (osmium.FileProcessor(str(PBF_PATH))
                 .with_areas()
                 .with_filter(osmium.filter.TagFilter(("boundary", "administrative"))))
    for obj in processor:
        if not obj.is_area():
            continue
        n_areas += 1
        try:
            geometry = json.loads(factory.create_multipolygon(obj))
        except Exception:
            n_bad += 1
            continue
        lat0, lon0, lat1, lon1 = _envelope(geometry)
        if lat1 < s or lat0 > n or lon1 < w or lon0 > e:
            continue
        tags = {t.k: t.v for t in obj.tags}
        level = tags.get("admin_level", "none")
        by_level[level].append({
            "type": "Feature",
            "properties": {
                "osm_id": obj.orig_id(),
                "osm_type": "way" if obj.from_way() else "relation",
                "admin_level": level,
                "name": tags.get("name", ""),
                "name_en": tags.get("name:en", ""),
                "name_ne": tags.get("name:ne", ""),
                "envelope_south_west_north_east": [lat0, lon0, lat1, lon1],
            },
            "geometry": geometry,
        })

    print(f"Read {n_areas} administrative areas in the whole extract"
          + (f" ({n_bad} with invalid geometry skipped)" if n_bad else "") + ".")
    if not by_level:
        raise RuntimeError("no administrative areas overlap the bounding box; nothing written")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for level in sorted(by_level, key=lambda v: (len(v), v)):
        features = sorted(by_level[level], key=lambda f: f["properties"]["osm_id"])
        names = [f["properties"]["name_en"] or f["properties"]["name"] for f in features]
        path = OUT_DIR / f"admin_boundaries_level{level}.geojson"
        print(f"  admin_level {level}: {len(features)} areas overlap the bbox, e.g. {names[:4]}")
        if path.exists():
            print(f"    skipping {path} (already there)")
            continue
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
        print(f"    -> {path}")


if __name__ == "__main__":
    main()

"""
fetch_osm_data.py
------------------
REAL data-collection script -- run this on a machine with normal
internet access (it will NOT work inside the sandbox this project was
scaffolded in, which blocks all external hosts except a narrow pip
allowlist and api.github.com).

Pulls real OpenStreetMap data for the Kathmandu Valley directly from the
Overpass API using plain `requests` (no osmnx needed, though you're
welcome to swap this for osmnx if you have it installed -- it queries
the same underlying Overpass data, this just avoids the extra
dependency):
  - road network (highway=*)
  - building footprints (building=*)
  - points of interest (amenity=*, shop=*, office=*)
  - existing EV charging stations (amenity=charging_station)
  - power infrastructure as an NEA-substation proxy (power=substation,
    power=line, power=tower) -- per the thesis's own Section 10 note
    that NEA open data + OSM electricity tags are the intended source

Usage:
    pip install requests   # only real dependency
    python fetch_osm_data.py

Outputs land in data/raw/osm/*.csv -- simple point/polyline CSVs
(lat/lon based) that data/harmonize.py (or your own geopandas pipeline,
if you have geopandas available locally) can pick up and reproject.
"""

import json
import subprocess
import time
from pathlib import Path

# Public Overpass endpoints -- if the first is rate-limited, the script
# automatically retries against the mirror.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# The public instances frequently answer 504 "server is probably too busy"
# or 429 for minutes at a time, so each query is retried over several rounds
# of all endpoints with a growing pause in between.
MAX_ROUNDS = 8

# Kathmandu Valley bounding box: south, west, north, east
BBOX = (27.60, 85.22, 27.80, 85.53)

OUT_DIR = Path("data/raw/osm")

# overpass-api.de answers 406 Not Acceptable to generic client User-Agents
# (curl's default included), so identify the script explicitly.
USER_AGENT = "kathmandu-ev-siting-thesis/1.0 (academic research)"


def run_overpass_query(query, timeout=900):
    # Overpass's public instances fingerprint and 406-block Python's
    # requests/urllib3 TLS+HTTP signature on this network, while curl gets
    # through fine with an identical query -- so shell out to curl instead
    # of using the requests library.
    # The response body is streamed to a temp file rather than captured in
    # memory, since the road/building dumps for the whole valley are large.
    last_err = None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    body_path = OUT_DIR / "_overpass_response.json.tmp"
    try:
        for round_no, endpoint in ((r, ep) for r in range(1, MAX_ROUNDS + 1)
                                   for ep in OVERPASS_ENDPOINTS):
            if round_no > 1 and endpoint == OVERPASS_ENDPOINTS[0]:
                wait = min(30 * 2 ** (round_no - 2), 300)
                print(f"  [..] all endpoints failed, retrying in {wait}s "
                      f"(round {round_no}/{MAX_ROUNDS})")
                time.sleep(wait)
            try:
                result = subprocess.run(
                    ["curl", "-s", "-S", "--max-time", str(timeout),
                     "-A", USER_AGENT,
                     "-o", str(body_path), "-w", "%{http_code}", "-X", "POST",
                     "--data-urlencode", f"data={query}", endpoint],
                    capture_output=True, encoding="utf-8", timeout=timeout + 30,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"curl exited {result.returncode}: {result.stderr.strip()}")
                status = int(result.stdout.strip())
                if status != 200:
                    snippet = body_path.read_text(encoding="utf-8", errors="replace")
                    # Overpass error pages bury the reason after boilerplate
                    if "</strong>:" in snippet:
                        snippet = snippet.split("</strong>:", 1)[1].split("<", 1)[0].strip()
                    snippet = snippet[:300]
                    raise RuntimeError(f"HTTP {status}: {snippet!r}")
                with open(body_path, encoding="utf-8") as f:
                    data = json.load(f)
                # Overpass reports server-side timeouts / out-of-memory as a
                # 200 with a "remark" and a truncated element list -- treat
                # that as a failure rather than saving partial data.
                if data.get("remark"):
                    raise RuntimeError(f"Overpass remark: {data['remark']}")
                return data
            except Exception as e:
                print(f"  [!] {endpoint} failed: {str(e)[:300]}")
                last_err = e
                time.sleep(2)
    finally:
        body_path.unlink(missing_ok=True)
    raise RuntimeError(f"All Overpass endpoints failed. Last error: {str(last_err)[:300]}")


def fetch_points(tag_filter, out_name, extra_tags=()):
    """tag_filter e.g. 'amenity=charging_station'."""
    out_path = OUT_DIR / f"{out_name}.csv"
    if out_path.exists():
        print(f"Skipping {out_name} (already fetched at {out_path})")
        return
    s, w, n, e = BBOX
    query = f"""
    [out:json][timeout:180];
    (
      node[{tag_filter}]({s},{w},{n},{e});
      way[{tag_filter}]({s},{w},{n},{e});
    );
    out center tags;
    """
    print(f"Fetching {out_name} ({tag_filter}) ...")
    data = run_overpass_query(query)
    rows = []
    for el in data.get("elements", []):
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags", {})
        row = {"osm_id": el["id"], "lat": lat, "lon": lon}
        for t in extra_tags:
            row[t] = tags.get(t, "")
        rows.append(row)
    _write_csv(out_name, rows)
    print(f"  -> {len(rows)} features")


def fetch_ways(tag_filter, out_name):
    """Roads/buildings: dump each way as a polyline of lat/lon pairs."""
    out_path = OUT_DIR / f"{out_name}.csv"
    if out_path.exists():
        print(f"Skipping {out_name} (already fetched at {out_path})")
        return
    s, w, n, e = BBOX
    query = f"""
    [out:json][timeout:600][maxsize:2147483648];
    way[{tag_filter}]({s},{w},{n},{e});
    out geom;
    """
    print(f"Fetching {out_name} ({tag_filter}) -- this can be slow/large ...")
    data = run_overpass_query(query)
    rows = []
    for el in data.get("elements", []):
        geom = el.get("geometry", [])
        if not geom:
            continue
        polyline = ";".join(f"{pt['lat']:.6f},{pt['lon']:.6f}" for pt in geom)
        tags = el.get("tags", {})
        rows.append({
            "way_id": el["id"],
            "highway": tags.get("highway", ""),
            "building": tags.get("building", ""),
            "polyline_lat_lon": polyline,
        })
    _write_csv(out_name, rows)
    print(f"  -> {len(rows)} features")


def _write_csv(name, rows):
    import csv
    import os
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.csv"
    # Never leave an empty or half-written CSV behind: the fetchers skip any
    # file that already exists, so a bad file would be silently kept on rerun.
    if not rows:
        raise RuntimeError(f"{name}: query returned 0 features; not writing {path}")
    tmp_path = path.with_suffix(".csv.tmp")
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    print(f"Kathmandu Valley bbox: {BBOX}")
    print("Access date/time (record this for your data-source table):",
          time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))

    fetch_points("amenity=charging_station", "existing_charging_stations",
                 extra_tags=["name", "operator", "capacity"])
    fetch_points("power=substation", "power_substations", extra_tags=["name", "voltage"])
    fetch_points("amenity", "amenity_pois", extra_tags=["amenity", "name"])
    fetch_points("shop", "shop_pois", extra_tags=["shop", "name"])
    fetch_ways("highway", "road_network")
    fetch_ways("building", "building_footprints")

    print("\nDone. Raw CSVs are in data/raw/osm/. Next: harmonize + reproject to EPSG:32645")
    print("(swap synthetic_data.py in run_pipeline.py for a loader over these files).")

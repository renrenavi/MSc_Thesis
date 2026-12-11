"""
build_charger_inventory.py
--------------------------
REAL data. Compiles an inventory of existing public EV charging stations
in the three valley districts from public listings, because OpenStreetMap
alone has only two.

Sources (each read from ONE public listing page per district, nothing else
from the sites; see data/SOURCES.md):

  osm        amenity=charging_station from the Geofabrik extract
             (data/raw/osm_study_area/existing_charging_stations.csv)
  nepalevs   nepalevs.com district pages (Kathmandu, Lalitpur, Bhaktapur):
             station name, address, coordinates, connectors, operator
  evnepal    ev-nepal.com Kathmandu listing page: name, address, coordinates
  chargingstationsnepal   chargingstationsnepal.com, the individual pages of
             the six NEA stations in the valley (NEA launch list of
             6 September 2023): name, chargers, coordinates
  NEA        the NEA annual report gives only a national count (62 stations),
             no list with locations.

Not used: evnewsnepal.com (its robots.txt asks for permission before the
dataset is reused), PlugShare and ChargeMap (no open listing).

Every directory entry is a CANDIDATE record: nobody has checked on the
ground that the station exists or works. The inventory therefore carries a
verification status per site:

  confirmed by 2+ sources   records from at least two different sources lie
                            within MERGE_M of each other
  single source             listed by one source only

Method: all records inside the three districts (OSM district polygons) are
grouped into sites (chained). Two records are the same site if they are
within MERGE_M (100 m) of each other and either come from the same source
(a directory often lists the CCS2 and GB/T chargers of one site
separately), or are within SAME_SPOT_M (30 m), or have similar names.
The best name similarity between records of different sources is reported
for each site so that the merges can be reviewed.

Outputs:
  data/raw/chargers/<source>_<page>.json   records exactly as extracted
  data/compiled/charger_records.csv        every record, with its site id
  data/compiled/charger_sites.csv          one row per site (used by the loader)

Usage:
    python scripts/build_charger_inventory.py            # uses saved extracts if present
    python scripts/build_charger_inventory.py --refresh  # fetches the pages again
"""

import argparse
import csv
import difflib
import html as html_lib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
import real_data  # noqa: E402
from geo_utils import wgs84_to_utm45n, STUDY_AREA_DISTRICTS  # noqa: E402

RAW_DIR = Path("data/raw/chargers")
OUT_DIR = Path("data/compiled")
OSM_FILE = Path("data/raw/osm_study_area/existing_charging_stations.csv")
DISTRICTS = Path("data/raw/osm_study_area/admin_boundaries_level6.geojson")
MUNICIPALITIES = Path("data/raw/osm_study_area/admin_boundaries_level7.geojson")
USER_AGENT = "Mozilla/5.0 (thesis research; kathmandu-ev-siting)"
MERGE_M = 100.0            # records farther apart than this are never the same site
SAME_SPOT_M = 30.0         # records of different sources this close are the same site whatever their names
NAME_SIMILARITY = 0.30     # between 30 m and 100 m, different sources must also have similar names

PAGES = [
    ("nepalevs", "kathmandu", "https://nepalevs.com/ev-charging-in-kathmandu/"),
    ("nepalevs", "lalitpur", "https://nepalevs.com/ev-charging-in-lalitpur/"),
    ("nepalevs", "bhaktapur", "https://nepalevs.com/ev-charging-in-bhaktapur/"),
    ("evnepal", "kathmandu", "https://www.ev-nepal.com/ev-charging-stations-in-kathmandu"),
]
# The six NEA stations in the valley (NEA's launch list of 6 September 2023,
# as reported by Nepal Press), each from its own page on
# chargingstationsnepal.com, a community-maintained directory.
CSN = "https://chargingstationsnepal.com/station/"
PAGES += [("chargingstationsnepal", key, CSN + uid) for key, uid in [
    ("nea_police_club", "0b719e40-5318-44fb-a2fc-71b516b60f3c"),
    ("nea_ratnapark", "e5588887-582b-4a82-b203-ccc2dca9f6e4"),
    ("nea_samakhushi", "13695c0e-89a0-4f0a-8036-8bb37bfbfb2e"),
    ("nea_balkhu", "1c7c33a1-8e77-47ef-a840-6c779a536b45"),
    ("nea_pulchowk", "bc7aa76f-ad1c-4016-8f21-5878e080a36c"),
    ("nea_kharipati", "7f0a6733-d6c5-4d5a-abcc-d77e586a9ce0"),
]]


def fetch(url):
    out = subprocess.run(["curl", "-s", "-L", "--fail", "--max-time", "90", "-A", USER_AGENT, url],
                         capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"could not fetch {url}: curl exited {out.returncode}")
    time.sleep(2)                       # be gentle: a handful of pages, seconds apart
    return out.stdout.decode("utf-8", errors="replace")


def parse_nepalevs(page):
    """Stations from the page's schema.org LocalBusiness entries (name,
    address, coordinates) joined with the visible cards (connectors,
    operator, opening hours) through the station id in the link."""
    cards = {}
    for block in re.findall(r'<article class="ncs-station-card".*?</article>', page, re.S):
        sid = re.search(r"station=(\d+)", block)
        if not sid:
            continue
        def text(cls):
            m = re.search(r'class="%s"[^>]*>(.*?)</(?:div|p|h3)>' % cls, block, re.S)
            return html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).strip() if m else ""
        badges = [html_lib.unescape(b).strip() for b in re.findall(r'ncs-city-badge[^>]*>(.*?)</span>', block, re.S)]
        cards[sid.group(1)] = dict(connectors="; ".join(badges),
                                   operator=re.sub(r"^\W+", "", text("ncs-card-op")),
                                   opening_hours=re.sub(r"^\W+", "", text("ncs-card-hours")))
    records = []
    for raw in re.findall(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', page, re.S):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for item in data.get("@graph", [data]) if isinstance(data, dict) else []:
            types = item.get("@type", [])
            if "LocalBusiness" not in (types if isinstance(types, list) else [types]):
                continue
            geo = item.get("geo") or {}
            if "latitude" not in geo:
                continue
            sid = (re.search(r"station=(\d+)", item.get("url", "")) or [None, ""])[1]
            address = item.get("address", "")
            if isinstance(address, dict):
                address = address.get("streetAddress", "")
            records.append(dict(source_id=sid, name=" ".join(item.get("name", "").split()), address=address,
                                lat=float(geo["latitude"]), lon=float(geo["longitude"]),
                                source_url=item.get("url", ""), **cards.get(sid, {})))
    return records


def parse_evnepal(page):
    """Stations from the page's schema.org ItemList (the list is embedded
    in a script as an escaped string)."""
    text = page.replace('\\"', '"').replace("\\\\", "\\")
    records = []
    pattern = re.compile(r'\{"@type":"ElectricVehicleChargingStation","name":"(.*?)","address":\{(.*?)\},'
                         r'"geo":\{"@type":"GeoCoordinates","latitude":([-\d.]+),"longitude":([-\d.]+)\}', re.S)
    seen = set()
    for name, addr, lat, lon in pattern.findall(text):
        street = re.search(r'"streetAddress":"(.*?)"', addr)
        key = (name, lat, lon)
        if key in seen:
            continue
        seen.add(key)
        records.append(dict(source_id="", name=" ".join(name.split()), address=street.group(1) if street else "",
                            lat=float(lat), lon=float(lon), source_url="", connectors="", operator="",
                            opening_hours=""))
    return records


def parse_chargingstationsnepal(page, url):
    """One station from its own page: the name and charger description
    from the page title, the coordinates from the page's directions link."""
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    parts = [t.strip() for t in " ".join(title.group(1).split()).split("|")] if title else [""]
    coords = re.search(r"/@(2[678]\.\d+),(8[3-8]\.\d+)", page)
    if not coords or not parts[0]:
        return []
    return [dict(source_id=url.rsplit("/", 1)[-1], name=parts[0], address="", lat=float(coords.group(1)),
                 lon=float(coords.group(2)), source_url=url, operator="NEA",
                 connectors="; ".join(t for t in parts[1:3] if "charger" in t.lower()), opening_hours="")]


def load_source(source, page_name, url, refresh):
    path = RAW_DIR / f"{source}_{page_name}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    page = fetch(url)
    if source == "chargingstationsnepal":
        records = parse_chargingstationsnepal(page, url)
    else:
        records = (parse_nepalevs if source == "nepalevs" else parse_evnepal)(page)
    if not records:
        raise RuntimeError(f"no stations found on {url}: the page layout may have changed")
    extract = dict(source=source, page=page_name, url=url,
                   accessed_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime()), n_records=len(records),
                   note="Public listing as shown on the page on the access date. Candidate records, not verified.",
                   records=records)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(extract, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return extract


def _norm(name):
    return re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()


def _name_similarity(a, b):
    return difflib.SequenceMatcher(None, " ".join(sorted(set(_norm(a)))), " ".join(sorted(set(_norm(b))))).ratio()


def _area_name(features, x, y):
    pt = np.array([[x, y]])
    for ft in features:
        if real_data._polygon_contains(ft["geometry"], pt)[0]:
            return ft["properties"]["name_en"] or ft["properties"]["name"]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="fetch the listing pages again")
    args = ap.parse_args()

    records = []
    with open(OSM_FILE, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            records.append(dict(source="osm", page="", source_id=f"{r['osm_type']} {r['osm_id']}", name=r["name"],
                                address="", lat=float(r["lat"]), lon=float(r["lon"]), operator=r["operator"],
                                connectors="", opening_hours="",
                                source_url=f"https://www.openstreetmap.org/{r['osm_type']}/{r['osm_id']}",
                                accessed_utc="OSM data as of 2026-10-12 20:21"))
    for source, page_name, url in PAGES:
        extract = load_source(source, page_name, url, args.refresh)
        print(f"{source} {page_name}: {extract['n_records']} listed (accessed {extract['accessed_utc']} UTC)"
              + (f" -> {extract['records'][0]['name']} @ {extract['records'][0]['lat']:.5f}, "
                 f"{extract['records'][0]['lon']:.5f}" if source == "chargingstationsnepal" else ""))
        for r in extract["records"]:
            records.append(dict(r, source=source, page=page_name, accessed_utc=extract["accessed_utc"],
                                source_url=r.get("source_url") or url))

    with open(DISTRICTS, encoding="utf-8") as f:
        districts = [ft for ft in json.load(f)["features"]
                     if (ft["properties"]["name_en"] or ft["properties"]["name"]) in STUDY_AREA_DISTRICTS]
    with open(MUNICIPALITIES, encoding="utf-8") as f:
        municipalities = json.load(f)["features"]
    x, y = wgs84_to_utm45n(np.array([r["lon"] for r in records]), np.array([r["lat"] for r in records]))
    inside = []
    for r, xi, yi in zip(records, x, y):
        r["x"], r["y"] = float(xi), float(yi)
        r["district"] = _area_name(districts, xi, yi)
        if r["district"]:
            r["municipality"] = _area_name(municipalities, xi, yi)
            inside.append(r)
    print(f"{len(records)} records in total; {len(inside)} inside the three districts; "
          f"{len(records) - len(inside)} outside (dropped)")

    # sites: records chained together within MERGE_M
    n = len(inside)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    px = np.array([r["x"] for r in inside])
    py = np.array([r["y"] for r in inside])
    for i in range(n):
        dist = np.hypot(px - px[i], py - py[i])
        for j in np.where(dist <= MERGE_M)[0]:
            a, b = inside[i], inside[int(j)]
            same_place = (a["source"] == b["source"] or dist[j] <= SAME_SPOT_M
                          or _name_similarity(a["name"], b["name"]) >= NAME_SIMILARITY)
            if same_place:
                parent[find(int(j))] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    order = sorted(groups.values(), key=lambda g: (-len({inside[i]["source"] for i in g}), inside[g[0]]["name"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sites = []
    for site_no, members in enumerate(order, start=1):
        recs = [inside[i] for i in members]
        for r in recs:
            r["site_id"] = site_no
        sources = sorted({r["source"] for r in recs})
        cross = [_name_similarity(a["name"], b["name"]) for a in recs for b in recs
                 if a["source"] < b["source"] and a["name"] and b["name"]]
        lead = next((r for r in recs if r["source"] == "nepalevs"), recs[0])
        spread = max(float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])) for a in recs for b in recs)
        sites.append(dict(
            site_id=site_no, name=lead["name"] or "(unnamed)", district=lead["district"],
            municipality=lead["municipality"],
            lat=round(float(np.mean([r["lat"] for r in recs])), 6),
            lon=round(float(np.mean([r["lon"] for r in recs])), 6),
            verification_status="confirmed by 2+ sources" if len(sources) >= 2 else "single source",
            sources="; ".join(sources), n_records=len(recs),
            operators="; ".join(sorted({r["operator"] for r in recs if r.get("operator")})),
            connectors=" | ".join(r["connectors"] for r in recs if r.get("connectors")),
            names_in_sources=" | ".join(f"{r['source']}: {r['name']}" for r in recs),
            best_name_similarity_across_sources=round(max(cross), 2) if cross else "",
            record_spread_m=round(spread),
            accessed_utc="; ".join(sorted({r["accessed_utc"] for r in recs}))))

    fields = ["site_id", "source", "page", "source_id", "name", "address", "lat", "lon", "district", "municipality",
              "operator", "connectors", "opening_hours", "source_url", "accessed_utc"]
    with open(OUT_DIR / "charger_records.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(inside, key=lambda r: (r["site_id"], r["source"])):
            w.writerow(r)
    with open(OUT_DIR / "charger_sites.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sites[0].keys()))
        w.writeheader()
        w.writerows(sites)

    confirmed = sum(s["verification_status"].startswith("confirmed") for s in sites)
    print(f"\n{len(sites)} sites: {confirmed} confirmed by 2+ sources, {len(sites) - confirmed} single source")
    by_district = {}
    for s in sites:
        by_district[s["district"]] = by_district.get(s["district"], 0) + 1
    print("by district:", by_district)
    doubtful = [s for s in sites if s["best_name_similarity_across_sources"] != ""
                and s["best_name_similarity_across_sources"] < 0.3]
    print(f"merged across sources with dissimilar names (review these): {len(doubtful)}")
    for s in doubtful:
        print("   ", s["site_id"], "|", s["names_in_sources"][:150])


if __name__ == "__main__":
    main()

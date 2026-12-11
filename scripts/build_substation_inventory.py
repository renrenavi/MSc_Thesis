"""
build_substation_inventory.py
-----------------------------
REAL data. Builds the substation inventory for the three valley districts
from two sources:

  NEA   "A Year in Review, Fiscal Year 2024/2025" (Nepal Electricity
        Authority), appendix "Status of High Voltage Transmission Line and
        Grid Substation", table "Existing high voltage grid substations",
        section A "Kathmandu Grid Division". This gives the official names,
        voltage ratios and transformer capacities. It gives NO coordinates.
  OSM   power=substation objects (data/raw/osm_study_area/power_substations.csv),
        which have coordinates but often no name.

Steps (each row of the output says which step located it):

  1. Download the NEA report if it is not on disk, and read the table out
     of the PDF text (data/raw/nea/kathmandu_grid_division_existing_substations.csv;
     every row keeps the text line it came from).
  2. Locate each NEA substation that is in service:
       a. by name, against the named OSM substations (spelling variants
          such as Siuchatar / Syuchatar are matched by string similarity);
          confidence "high" if the names agree, "medium" if only after
          dropping the word "New";
       b. otherwise by its locality: the neighbourhood the substation is
          named after is looked up in Nominatim (OpenStreetMap's geocoder).
          If an unnamed OSM substation lies within NEAR_LOCALITY_M of that
          point, the substation is placed there (confidence "medium");
          if not, it is placed at the locality point itself (confidence
          "low": it may be off by a kilometre or more).
  3. Keep only substations inside Kathmandu, Lalitpur or Bhaktapur
     district (OSM district polygons).
  4. Add the OSM substations that step 2 did not use, merging OSM objects
     within MERGE_M of each other or of an NEA substation.

Outputs:
  data/raw/nea/kathmandu_grid_division_existing_substations.csv   (step 1)
  data/raw/nea/nominatim_locality_lookups.json                    (step 2b, as returned)
  data/compiled/substations.csv                the inventory used by the loader
  data/compiled/substations_not_in_service.csv NEA substations under construction
                                               or planned in the valley (names only)

Nothing is typed in by hand except (i) which locality each unmatched
substation is named after and (ii) the names of the under-construction and
planned valley substations, which the script checks against the PDF text.

Usage:
    pip install pypdf
    python scripts/build_substation_inventory.py
"""

import csv
import difflib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
import real_data  # noqa: E402
from geo_utils import wgs84_to_utm45n, STUDY_AREA_DISTRICTS  # noqa: E402

NEA_URL = "https://www.nea.org.np/uploads/shares/publication/77022320.pdf"
NEA_TITLE = "Nepal Electricity Authority, A Year in Review, Fiscal Year 2024/2025"
NEA_DIR = Path("data/raw/nea")
NEA_PDF = NEA_DIR / "nea_a_year_in_review_fy2024-25.pdf"
NEA_TABLE = NEA_DIR / "kathmandu_grid_division_existing_substations.csv"
LOOKUPS = NEA_DIR / "nominatim_locality_lookups.json"
OSM_SUBSTATIONS = Path("data/raw/osm_study_area/power_substations.csv")
DISTRICTS = Path("data/raw/osm_study_area/admin_boundaries_level6.geojson")
MUNICIPALITIES = Path("data/raw/osm_study_area/admin_boundaries_level7.geojson")
OUT_DIR = Path("data/compiled")
USER_AGENT = "kathmandu-ev-siting-thesis/1.0 (academic research)"

NAME_SIMILARITY = 0.80
NOT_IN_SERVICE_MATCH_M = 1000.0
NEAR_LOCALITY_M = 700.0
MERGE_M = 300.0

# Substations the OSM names do not identify: the locality each is named
# after, as a Nominatim query. K3: the same NEA report lists the planned
# upgrade as "Singhdarbar (k3)" (planned-substations table).
LOCALITY_QUERY = {
    "New Chabel": "Chabahil, Kathmandu",
    "Lainchour": "Lainchaur, Kathmandu",
    "Teku": "Teku, Kathmandu",
    "K3": "Singha Durbar, Kathmandu",
    "Mulpani": "Mulpani, Kathmandu",
}

# Positions supplied by Avi on 2026-10-13 for the four substations that OSM
# does not identify: three Google Maps place links (resolved by following
# the short link and reading the place pin, the !3d / !4d values of the
# final URL) and one pair of coordinates. They replace the locality points.
# name: (lat, lon, what Avi sent, Google Maps place name)
AVI_SUPPLIED = {
    "Lainchour": (27.7180911, 85.3157972, "https://maps.app.goo.gl/g83rkRTQzo7Mgyoy5", "Lainchaur Substation"),
    "Teku": (27.6974, 85.3048, "coordinates 27.6974 N, 85.3048 E", ""),
    "K3": (27.7004024, 85.3237724, "https://maps.app.goo.gl/Jh7G6tSm8LHjqATs8", "K3 Electrical Substation"),
    "Mulpani": (27.7130854, 85.3920856, "https://maps.app.goo.gl/XhBUvhjHNaUrddpaA", "Mulpani substation"),
}

# Substations known NOT to be in service whose sites may already be mapped
# in OSM. An unnamed OSM substation within NOT_IN_SERVICE_MATCH_M of one of
# these localities is taken to be that substation and is kept out of the
# model. (name, Nominatim query, why it is not in service)
NOT_IN_SERVICE_LOCALITIES = [
    ("Chobhar", "Chobhar, Kirtipur",
     "not energised as of 7 October 2026 (Spotlight Nepal, 7 Oct 2026; NEA A Year in Review FY 2025/26, p. 30)"),
    ("Changunarayan", "Changunarayan, Bhaktapur",
     "built but awaiting commissioning as of March 2025 (The Annapurna Express, 3 Mar 2025); no later source"),
    ("Thimi", "Madhyapur Thimi, Bhaktapur", "under construction per NEA A Year in Review FY 2024/25; not confirmed in service"),
]
# Notes attached to in-service substations whose status is less than certain.
STATUS_NOTES = {
    "Mulpani": "status per NEA A Year in Review FY 2024/25 (p. 179 lists it as existing); news in March 2025 "
               "described it as in its final stages",
}

# Valley substations in the report's "Under construction" and "Planned and
# proposed" tables (those tables are laid out by project and cannot be
# parsed reliably, so the names are listed here and checked against the
# PDF text). Which projects are in the valley is Claude's reading of the
# project names; Avi to confirm.
NOT_IN_SERVICE = [
    ("Chobhar", "under construction", "Kathmandu Valley Transmission Capacity Reinforcement Project", "132/11"),
    ("Futung", "under construction", "Kathmandu Valley Transmission Capacity Reinforcement Project", "132/11"),
    ("Thimi", "under construction", "Kathmandu Valley Transmission Capacity Reinforcement Project", "132/11"),
    ("Lapsiphedi", "under construction", "Lapsiphedi and Changunarayan SS Project", "220/132, 132/11, 400/220"),
    ("Changunarayan", "under construction", "Lapsiphedi and Changunarayan SS Project", "132/11"),
    ("Teku", "under construction (132/66 addition to the existing substation)",
     "Lapsiphedi and Changunarayan SS Project", "132/66"),
    ("Balkumari", "under construction", "Kathmandu Valley Transmission Capacity Reinforcement Project (Phase II)",
     "132/66, 132/11"),
    ("New Patan", "under construction (132 kV upgrade of the existing substation)", "132 kV New Patan substation",
     "132/66, 132/11"),
    ("Ratnapark", "planned", "Kathmandu Valley System Reinforcement", "132/11"),
    ("Singhdarbar", "planned (132/11 at the existing K3 site)", "Kathmandu Valley System Reinforcement", "132/11"),
    ("Maharajgunj", "planned", "Kathmandu Valley System Reinforcement", "132/11"),
    ("Sirutar", "planned", "Kathmandu Valley System Reinforcement", "132/11"),
]


# ---------------------------------------------------------------- step 1: the NEA table

def download_report():
    if NEA_PDF.exists():
        return
    NEA_DIR.mkdir(parents=True, exist_ok=True)
    part = NEA_PDF.with_name(NEA_PDF.name + ".part")
    print(f"Downloading {NEA_URL} ...")
    try:
        r = subprocess.run(["curl", "-L", "-s", "-S", "--fail", "-A", "Mozilla/5.0 (thesis research)",
                            "-o", str(part), NEA_URL], capture_output=True, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"curl exited {r.returncode}: {r.stderr.strip()}")
        os.replace(part, NEA_PDF)
    finally:
        part.unlink(missing_ok=True)


def read_report_pages():
    from pypdf import PdfReader
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(str(NEA_PDF)).pages)]


ROW = re.compile(r"^(?:(\d+)\s+(.+?)\s+)?(\d{2,3}/\d{2,3})\s+(-?[\d.]+)(?:\s+(-?[\d.]+))?(?:\s+(-?[\d.]+))?$")


def parse_kathmandu_grid_division(pages):
    """Rows of section A of the existing-substations table: one per
    transformer bank. The three numbers after the voltage ratio are the
    capacity in FY 2080/81, in FY 2081/82 and the increment. Where the PDF
    has an empty cell only two numbers come out: 'x -x' is a bank taken out
    of service (capacity now 0); 'x x' is a new bank (no capacity before)."""
    start = next(i for i, (_, t) in enumerate(pages) if "Existing high voltage grid substations" in t
                 and "A Kathmandu Grid Division" in t)
    rows, current, in_section = [], None, False
    for page_no, text in pages[start:start + 3]:
        for line in text.splitlines():
            line = " ".join(line.split())
            if line.startswith("A Kathmandu Grid Division"):
                in_section = True
                continue
            if line.startswith("B Hetauda Grid Division"):
                return rows
            if not in_section:
                continue
            m = ROW.match(line)
            if not m:
                continue
            if m.group(1):
                current = (int(m.group(1)), m.group(2).strip())
            nums = [float(x) for x in m.groups()[3:] if x is not None]
            if len(nums) == 3:
                before, now, inc = nums
            elif len(nums) == 2 and nums[1] < 0:
                before, now, inc = nums[0], 0.0, nums[1]
            elif len(nums) == 2:
                before, now, inc = 0.0, nums[0], nums[1]
            else:
                raise ValueError(f"cannot read capacities from: {line!r}")
            rows.append(dict(s_no=current[0], substation=current[1], voltage_ratio_kv=m.group(3),
                             capacity_mva_fy2080_81=before, capacity_mva_fy2081_82=now, increment_mva=inc,
                             pdf_page=page_no, source_text=line))
    raise ValueError("end of the Kathmandu Grid Division section not found")


# ---------------------------------------------------------------- step 2: locating

def _norm(name, drop_new=False):
    s = name.lower()
    for word in ("sub station", "substation", "powerstation", "power station", "nea"):
        s = s.replace(word, " ")
    if drop_new:
        s = re.sub(r"\bnew\b", " ", s)
    return re.sub(r"[^a-z0-9]", "", s)


def _similar(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def nominatim(query, cache):
    if query not in cache:
        url = ("https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&countrycodes=np&q="
               + query.replace(" ", "+").replace(",", "%2C"))
        out = subprocess.run(["curl", "-s", "--max-time", "40", "-A", USER_AGENT, url],
                             capture_output=True, encoding="utf-8").stdout
        cache[query] = dict(accessed_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime()), url=url,
                            results=json.loads(out))
        time.sleep(1.2)          # Nominatim's usage policy: at most one request per second
    return cache[query]["results"]


def _dist_m(lat1, lon1, lat2, lon2):
    x, y = wgs84_to_utm45n(np.array([lon1, lon2]), np.array([lat1, lat2]))
    return float(np.hypot(x[0] - x[1], y[0] - y[1]))


def _area_name(features, lat, lon):
    x, y = wgs84_to_utm45n(np.array([lon]), np.array([lat]))
    pt = np.column_stack([x, y])
    for ft in features:
        if real_data._polygon_contains(ft["geometry"], pt)[0]:
            return ft["properties"]["name_en"] or ft["properties"]["name"]
    return ""


def main():
    print("Access date/time (record this in data/SOURCES.md):", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    download_report()
    pages = read_report_pages()
    table = parse_kathmandu_grid_division(pages)
    NEA_DIR.mkdir(parents=True, exist_ok=True)
    with open(NEA_TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    names = list(dict.fromkeys(r["substation"] for r in table))
    print(f"NEA table: {len(table)} transformer rows, {len(names)} substations in the Kathmandu Grid Division")

    all_text = "\n".join(t for _, t in pages)
    for name, *_ in NOT_IN_SERVICE:
        assert name.lower() in all_text.lower(), f"{name} not found in the NEA report text"

    with open(OSM_SUBSTATIONS, encoding="utf-8", newline="") as f:
        osm = [dict(r, lat=float(r["lat"]), lon=float(r["lon"]), used=False) for r in csv.DictReader(f)]
    with open(DISTRICTS, encoding="utf-8") as f:
        districts = json.load(f)["features"]
    with open(MUNICIPALITIES, encoding="utf-8") as f:
        municipalities = json.load(f)["features"]
    cache = json.loads(LOOKUPS.read_text(encoding="utf-8")) if LOOKUPS.exists() else {}

    inventory, outside = [], []
    for name in names:
        bank = [r for r in table if r["substation"] == name]
        capacity = round(sum(r["capacity_mva_fy2081_82"] for r in bank), 2)
        voltages = sorted({int(v) for r in bank for v in r["voltage_ratio_kv"].split("/")}, reverse=True)
        base = dict(name=name, nea_listed="yes", nea_capacity_mva=capacity,
                    nea_voltage_levels_kv="/".join(str(v) for v in voltages),
                    status="in service" if capacity > 0 else "not in service (capacity removed in FY 2081/82)")
        # a. by name against named OSM substations
        best = None
        for drop_new, conf in ((False, "high"), (True, "medium")):
            scored = [(_similar(_norm(name, drop_new), _norm(o["name"], drop_new)), o) for o in osm if o["name"]]
            scored = [s for s in scored if s[0] >= NAME_SIMILARITY]
            if scored:
                top = max(s[0] for s in scored)
                best = ([o for s, o in scored if s == top], conf, top)
                break
        if best:
            members, conf, score = best
            # every OSM object of that site (e.g. the 132 kV and 66 kV yards mapped separately)
            members = [o for o in osm if any(_dist_m(o["lat"], o["lon"], m["lat"], m["lon"]) <= MERGE_M for m in members)]
            for o in members:
                o["used"] = True
            lat = float(np.mean([o["lat"] for o in members]))
            lon = float(np.mean([o["lon"] for o in members]))
            row = dict(base, lat=lat, lon=lon, location_confidence=conf,
                       location_method="name match with OSM substation"
                                       + ("" if conf == "high" else " after dropping 'New'"),
                       location_source="OSM " + "; ".join(f"{o['osm_type']} {o['osm_id']} ({o['name'] or 'unnamed'})"
                                                          for o in members))
        elif name in AVI_SUPPLIED:
            alat, alon, sent, place = AVI_SUPPLIED[name]
            res = nominatim(LOCALITY_QUERY[name], cache) if name in LOCALITY_QUERY else []
            checks = []
            if res:
                checks.append(f"{_dist_m(alat, alon, float(res[0]['lat']), float(res[0]['lon'])):.0f} m from the "
                              f"Nominatim point for '{LOCALITY_QUERY[name]}'")
            near = sorted((_dist_m(alat, alon, o["lat"], o["lon"]), o) for o in osm)
            checks.append(f"nearest OSM substation {near[0][0]:.0f} m away "
                          f"({near[0][1]['osm_type']} {near[0][1]['osm_id']})")
            row = dict(base, lat=alat, lon=alon, location_confidence="Avi-supplied, Google Maps",
                       location_method="position supplied by Avi on 2026-10-13"
                                       + (f" (Google Maps place '{place}')" if place else " (coordinates)")
                                       + "; check: " + "; ".join(checks),
                       location_source=f"Avi-supplied, Google Maps, 2026-10-13: {sent}")
        elif name in LOCALITY_QUERY:
            res = nominatim(LOCALITY_QUERY[name], cache)
            if not res:
                row = dict(base, lat="", lon="", location_confidence="none",
                           location_method="locality not found in Nominatim", location_source="")
            else:
                plat, plon = float(res[0]["lat"]), float(res[0]["lon"])
                near = sorted((_dist_m(plat, plon, o["lat"], o["lon"]), o) for o in osm
                              if not o["name"] and not o["used"])
                src = f"Nominatim '{LOCALITY_QUERY[name]}' -> OSM {res[0]['osm_type']} {res[0]['osm_id']}"
                if near and near[0][0] <= NEAR_LOCALITY_M:
                    d, o = near[0]
                    o["used"] = True
                    row = dict(base, lat=o["lat"], lon=o["lon"], location_confidence="medium",
                               location_method=f"unnamed OSM substation {d:.0f} m from the locality point",
                               location_source=f"OSM {o['osm_type']} {o['osm_id']}; {src}")
                else:
                    row = dict(base, lat=plat, lon=plon, location_confidence="low",
                               location_method="locality point only (no OSM substation within "
                                               f"{NEAR_LOCALITY_M:.0f} m); may be off by a kilometre or more",
                               location_source=src)
        else:
            row = dict(base, lat="", lon="", location_confidence="none", location_method="not located",
                       location_source="")
        if row["lat"] != "":
            row["district"] = _area_name(districts, row["lat"], row["lon"])
            row["municipality"] = _area_name(municipalities, row["lat"], row["lon"])
        else:
            row["district"] = row["municipality"] = ""
        (inventory if row["district"] in STUDY_AREA_DISTRICTS else outside).append(row)

    # 4. OSM substations not matched to an NEA entry
    for o in osm:
        if o["used"]:
            continue
        district = _area_name(districts, o["lat"], o["lon"])
        if district not in STUDY_AREA_DISTRICTS:
            continue
        close = [r for r in inventory if r["lat"] != "" and _dist_m(o["lat"], o["lon"], r["lat"], r["lon"]) <= MERGE_M]
        if close:
            close[0]["location_source"] += f"; also OSM {o['osm_type']} {o['osm_id']} within {MERGE_M:.0f} m (merged)"
            continue
        status = "mapped in OSM; not identified in the NEA grid-substation table"
        for nis_name, query, reason in NOT_IN_SERVICE_LOCALITIES:
            res = nominatim(query, cache)
            if res and not o["name"]:
                d = _dist_m(float(res[0]["lat"]), float(res[0]["lon"]), o["lat"], o["lon"])
                if d <= NOT_IN_SERVICE_MATCH_M:
                    status = (f"mapped in OSM; probably the {nis_name} substation ({d:.0f} m from the locality "
                              f"point), which is {reason}")
                    break
        inventory.append(dict(name=o["name"], nea_listed="no", nea_capacity_mva="", nea_voltage_levels_kv="",
                              status=status,
                              lat=o["lat"], lon=o["lon"], location_confidence="high",
                              location_method="OSM position", location_source=f"OSM {o['osm_type']} {o['osm_id']}",
                              district=district, municipality=_area_name(municipalities, o["lat"], o["lon"])))

    LOOKUPS.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in inventory:
        r["status_note"] = STATUS_NOTES.get(r["name"], "")
        r["use_in_model"] = "yes" if (r["lat"] != "" and r["status"] in
                                      ("in service", "mapped in OSM; not identified in the NEA grid-substation table")) \
            else "no"
        r["osm_voltage"] = ""
    fields = ["name", "district", "municipality", "lat", "lon", "status", "use_in_model", "nea_listed",
              "nea_voltage_levels_kv", "nea_capacity_mva", "location_confidence", "location_method",
              "location_source", "status_note"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "substations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in inventory:
            w.writerow({k: (f"{v:.6f}" if k in ("lat", "lon") and v != "" else v) for k, v in r.items()})
    with open(OUT_DIR / "substations_excluded.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "nea_voltage_levels_kv", "nea_capacity_mva", "status", "reason_excluded"])
        for r in outside:
            reason = (f"located in {r['district']} district, outside the study area" if r["district"] else
                      "not located: no OSM substation with this name in the study-area box and no locality rule; "
                      "the name refers to a place outside the three valley districts (to be confirmed)")
            w.writerow([r["name"], r["nea_voltage_levels_kv"], r["nea_capacity_mva"], r["status"], reason])
    with open(OUT_DIR / "substations_not_in_service.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "nea_project", "voltage_ratio_kv", "source"])
        for name, status, project, ratio in NOT_IN_SERVICE:
            w.writerow([name, status, project, ratio, NEA_TITLE + ", appendix tables of under-construction and "
                        "planned grid substations"])

    print(f"\nInventory: {len(inventory)} substations in the three districts "
          f"({sum(r['nea_listed'] == 'yes' for r in inventory)} from the NEA table, "
          f"{sum(r['nea_listed'] == 'no' for r in inventory)} OSM only)")
    for r in inventory:
        print(f"  {(r['name'] or '(unnamed)'):22s} {r['district']:10s} {str(r['nea_voltage_levels_kv']):11s} "
              f"{str(r['nea_capacity_mva']):7s} MVA  {r['location_confidence']:6s} {r['location_method'][:60]}")
    print(f"\nNEA Kathmandu Grid Division substations outside the three districts or not located "
          f"({len(outside)}): " + ", ".join(f"{r['name']} [{r['district'] or r['location_method']}]" for r in outside))
    print(f"Not in service, listed separately: {len(NOT_IN_SERVICE)}")


if __name__ == "__main__":
    main()

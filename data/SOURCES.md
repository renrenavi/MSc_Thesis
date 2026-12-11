# Data sources

One row per dataset file (CLAUDE.md ground rule 3). Add the row when the file
is fetched, not afterwards. Real data only: every row of every file must come
from the source named here, with no hand edits.

**Everything listed here is REAL data.** None of it is wired into the
pipeline yet; the runners still use `src/synthetic_data.py`.

Bounding box for all files (WGS84): south 27.60, west 85.22, north 27.80,
east 85.53 (a rectangle around the Kathmandu Valley, not the valley's or the
districts' outline).

| Dataset | Source / URL | Access date (UTC) | Licence | Coverage | File path | Rows / size | Cleaning applied | Notes |
|---|---|---|---|---|---|---|---|---|
| Existing EV charging stations (OSM `amenity=charging_station`, nodes and ways) | OpenStreetMap via Overpass API, `scripts/fetch_osm_data.py` | 2026-08-23 (from the file timestamp, 05:25 UTC; the fetch time itself was not recorded) | ODbL 1.0, (c) OpenStreetMap contributors | bbox above | `data/raw/osm/existing_charging_stations.csv` | 2 rows, 125 B | None. Ways reduced to their centre point by Overpass (`out center`). | Only 2 stations: OSM is badly incomplete for this layer. Endpoint used is not recorded. Relations are not queried. |
| Power substations (OSM `power=substation`, nodes and ways) | OpenStreetMap via Overpass API, `scripts/fetch_osm_data.py` | 2026-08-23 (from the file timestamp, 05:25 UTC; the fetch time itself was not recorded) | ODbL 1.0, (c) OpenStreetMap contributors | bbox above | `data/raw/osm/power_substations.csv` | 17 rows, 830 B | None. Ways reduced to their centre point. | Contains apparent duplicates (Baneshwar, Bhaktapur) and mixed voltage formats ("66000", "132000;66000", "66000,11000"); not cleaned in the raw file. |
| Amenity points of interest (OSM `amenity=*`, nodes and ways) | OpenStreetMap via Overpass API (overpass-api.de or a mirror; the script does not log which answered), `scripts/fetch_osm_data.py` | 2026-10-12 09:53 | ODbL 1.0, (c) OpenStreetMap contributors | bbox above | `data/raw/osm/amenity_pois.csv` | 18,334 rows, 1.21 MB | None. Ways reduced to their centre point. Columns: osm_id, lat, lon, amenity, name. | No duplicate IDs. `osm_id` does not record whether the element is a node or a way. |
| Shop points of interest (OSM `shop=*`, nodes and ways) | OpenStreetMap via Overpass API (as above), `scripts/fetch_osm_data.py` | 2026-10-12 09:53 | ODbL 1.0, (c) OpenStreetMap contributors | bbox above | `data/raw/osm/shop_pois.csv` | 18,683 rows, 1.13 MB | None. Ways reduced to their centre point. Columns: osm_id, lat, lon, shop, name. | No duplicate IDs. |
| Population, WorldPop 2020 constrained, 100 m, people per pixel (national raster) | WorldPop, https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/NPL/npl_ppp_2020_constrained.tif (dataset page: https://hub.worldpop.org/geodata/summary?id=49839) | 2026-10-13 05:48 | CC BY 4.0 | Nepal | `data/raw/worldpop/npl_ppp_2020_constrained.tif` (not in git: `*.tif` is ignored) | 5,051,464 bytes; 4919 x 9772 pixels; file dated 2020-09-20 on the server | None (file as downloaded). | Not UN-adjusted; not the default. National sum of the raster: 35.48 million. sha256 `9050709d357ac29123d55044cd656e5a9936a2ca14a73cb8b6f635ee479bc9bc`. |
| Population, clipped to the valley, not UN-adjusted (**not the default**; kept for comparison) | Derived from the raster above by `scripts/fetch_worldpop.py` | 2026-10-13 05:49 | CC BY 4.0 | bbox above | `data/raw/worldpop/kathmandu_valley_npl_ppp_2020_constrained.csv` (renamed on 2026-10-13 from `kathmandu_valley_population.csv`; contents unchanged) | 33,311 rows, 984 kB | Clipped to the bbox; nodata (-99999) set to 0; cells with population 0 dropped; cell centres written as lon, lat (6 decimals), population (4 decimals). | The cells sum to 7.76 million, far above the roughly 3 million census population of the three valley districts. Every cell is exactly 1.4034 times the UN-adjusted value. See `docs/decisions.md`. |
| Population, WorldPop 2020 constrained, UN-adjusted, 100 m, people per pixel (national raster). **Default population source.** | WorldPop, https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/NPL/npl_ppp_2020_UNadj_constrained.tif | 2026-10-13 06:41 | CC BY 4.0 | Nepal | `data/raw/worldpop/npl_ppp_2020_UNadj_constrained.tif` (not in git: `*.tif` is ignored) | 2,332,435 bytes; 4919 x 9772 pixels; file dated 2020-09-20 on the server; sha256 `dd216a54aee0637675ef1965b93099a0e75b9921bcff9be698c32932fe0e80dd` | None (file as downloaded). | National sum of the raster: 25.28 million. |
| Population, clipped to the valley, UN-adjusted. **Default population layer.** | Derived from the raster above by `scripts/fetch_worldpop.py` | 2026-10-13 06:41 | CC BY 4.0 | bbox above | `data/raw/worldpop/kathmandu_valley_npl_ppp_2020_UNadj_constrained.csv` | 33,311 rows, 980 kB | Clipped to the bbox; nodata (-99999) set to 0; cells with population 0 dropped; cell centres written as lon, lat (6 decimals), population (4 decimals). | The cells sum to 5.53 million, still well above the census. Use it for the spatial pattern only; quote the 2021 census for absolute population figures. |
| OSM Nepal country extract (all OSM data for Nepal) | Geofabrik, https://download.geofabrik.de/asia/nepal-latest.osm.pbf, which resolved to https://download.geofabrik.de/asia/nepal-261012.osm.pbf | 2026-10-13 06:00 | ODbL 1.0, (c) OpenStreetMap contributors | Nepal; OSM data as of 2026-10-12 20:21:35 UTC (the extract's replication timestamp) | `data/raw/osm/geofabrik/nepal-latest.osm.pbf` (not in git: `*.pbf` is ignored) | 414,625,289 bytes; sha256 `d4241cf0dbd706cac2beba287f4e9c3205cd8a80b039911391cdb3a6db35cf2b` | None (file as downloaded). | Used instead of the Overpass API for the two rows below, because all public Overpass servers answered HTTP 504 on 2026-10-12 and 2026-10-13. Geofabrik keeps dated extracts only for a limited time, so keep this file. |
| Road network (OSM ways with `highway=*`) | Derived from the Geofabrik extract above by `scripts/fetch_osm_geofabrik.py` | 2026-10-13 06:00 (data as of 2026-10-12 20:21 UTC) | ODbL 1.0, (c) OpenStreetMap contributors | Ways with at least one node inside the bbox above; each way's full geometry is kept, including nodes outside the box | `data/raw/osm/road_network.csv` | 43,228 rows, 10.97 MB; sha256 `deb35a0f5ed6b8b4c8b923ca2fff4db646770767bbba6d507cbdcd26b05b752f` | None. Columns as written by `fetch_osm_data.py`: way_id, highway, building, polyline_lat_lon ("lat,lon;..." with 6 decimals). | No duplicate IDs. 496,086 polyline points. Most common types: residential 21,918; path 5,494; service 4,534. Node IDs are not kept, so junctions have to be found by matching coordinates. Relations are not included. |
| Building footprints (OSM ways with `building=*`) | Derived from the Geofabrik extract above by `scripts/fetch_osm_geofabrik.py` | 2026-10-13 06:00 (data as of 2026-10-12 20:21 UTC) | ODbL 1.0, (c) OpenStreetMap contributors | Ways with at least one node inside the bbox above | `data/raw/osm/building_footprints.csv` (not in git: 60 MB; see Notes) | 457,018 rows, 59.78 MB; sha256 `c4250af8d5e84fb3c4d64da5cfa05af0c36ce0a015410cee273bb5a46bf991e6` | None. Same columns as the road file. | No duplicate IDs; every polyline is closed. 2,566,915 polyline points. 432,075 are tagged only `building=yes`. Kept out of git because of its size; it can be re-created from the extract above with the script. Buildings mapped as multipolygon relations are not included. |
| Administrative boundaries (OSM `boundary=administrative`), one file per admin_level: 2 country (1 area), 4 province (1), 6 district (8), 7 municipality (26), 9 ward (256) | Derived from the Geofabrik extract above by `scripts/fetch_admin_boundaries.py` | 2026-10-13 07:29 (data as of 2026-10-12 20:21 UTC) | ODbL 1.0, (c) OpenStreetMap contributors | Every administrative area whose outline overlaps the bbox above, kept whole (not clipped) | `data/raw/osm/admin_boundaries_level2.geojson`, `..._level4`, `..._level6`, `..._level7`, `..._level9` | 0.2 to 1.2 MB each; level 7 sha256 `8da91e7264d9b063ac611f167517fdba1437cce47c317f5a0c3013f264233193` | None. Geometry exactly as assembled by osmium from the OSM relations; properties: osm_id, osm_type, admin_level, name, name_en, name_ne. | Level 7 (municipalities) is used for the equity zones; 25 of the 26 contain grid cells. 18 administrative areas in the national extract had invalid geometry and were skipped; whether any of them lies in this area was not checked, but only 4 of the 4,290 grid cells (400 m) fall in no municipality. Not checked against the Survey Department's official boundaries. |

## Study-area files (used by `src/real_data.py` since 2026-10-13)

The rows above are the first fetches, for the rectangle south 27.60, west
85.22, north 27.80, east 85.53. They are kept but **no longer used by the
loader**. On 2026-10-13 the study area became the municipalities of the
three valley districts, so every layer was extracted again for the larger
box south 27.40, west 85.18, north 27.83, east 85.57
(`geo_utils.STUDY_AREA_BBOX`), all OSM layers from the one Geofabrik
extract listed above (OSM data as of 2026-10-12 20:21:35 UTC). All REAL.

| Dataset | Source / URL | Access date (UTC) | Licence | Coverage | File path | Rows / size | Cleaning applied | Notes |
|---|---|---|---|---|---|---|---|---|
| Points of interest: every OSM node or way with an `amenity`, `shop`, `tourism` or `office` tag | Derived from the Geofabrik extract by `scripts/fetch_osm_study_area.py` | 2026-10-13 10:11 | ODbL 1.0, (c) OpenStreetMap contributors | Study-area box; nodes inside it, ways with at least one node inside it | `data/raw/osm_study_area/pois.csv` | 44,540 rows, 3.17 MB | None. Ways reduced to the centre of their bounding box. Columns: osm_type, osm_id, lat, lon, amenity, shop, tourism, office, name. | Unfiltered. The loader counts only the EV-relevant types listed in `docs/data_spec.md` (16,709 features). Cross-check: inside the old rectangle this file has 36,966 amenity/shop features against 36,968 in the Overpass files. |
| Power substations (`power=substation`, nodes and ways) | As above | 2026-10-13 10:11 | ODbL 1.0 | Study-area box | `data/raw/osm_study_area/power_substations.csv` | 18 rows, 953 B | None. Columns: osm_type, osm_id, lat, lon, name, voltage. | The 17 from the earlier file plus one near the eastern edge. Still OSM only; no NEA list. |
| Existing EV charging stations (`amenity=charging_station`) | As above | 2026-10-13 10:11 | ODbL 1.0 | Study-area box | `data/raw/osm_study_area/existing_charging_stations.csv` | 2 rows, 144 B | None. | The same two stations as before: OSM has no others in the larger area either. |
| Road network (ways with `highway=*`) | As above | 2026-10-13 10:11 | ODbL 1.0 | Study-area box; ways kept whole | `data/raw/osm_study_area/road_network.csv` | 54,603 rows, 18.2 MB | None. Columns: way_id, highway, building, polyline_lat_lon. | The loader uses the 39,460 motorable ways. |
| Building footprints (ways with `building=*`) | As above | 2026-10-13 10:11 | ODbL 1.0 | Study-area box | `data/raw/osm_study_area/building_footprints.csv` (not in git: 72 MB) | 556,370 rows, 71.9 MB | None. | Not used yet. Re-creatable with the script. |
| Administrative boundaries: districts (level 6, 10 areas), municipalities (level 7, 43), wards (level 9, 356) | As above | 2026-10-13 10:11 | ODbL 1.0 | Every area overlapping the study-area box, kept whole | `data/raw/osm_study_area/admin_boundaries_level6.geojson`, `..._level7`, `..._level9` | 0.6, 0.8 and 2.0 MB | None. Geometry as assembled by osmium. | The loader keeps the 21 municipalities whose centroid lies in Kathmandu, Lalitpur or Bhaktapur district (11, 6 and 4), which matches the official counts. Not checked against Survey Department boundaries. |
| Population, UN-adjusted, clipped to the study-area box | Derived from `npl_ppp_2020_UNadj_constrained.tif` (above) by `scripts/fetch_worldpop.py --study-area` | 2026-10-13 10:18 (raster downloaded 06:41) | CC BY 4.0 | Study-area box | `data/raw/worldpop/study_area_npl_ppp_2020_UNadj_constrained.csv` | 37,198 rows, 1.09 MB | Clipped; nodata set to 0; cells with population 0 dropped. | 5.70 million in the box; 5.61 million inside the 21 municipalities, still far above the 2021 census. Pattern only. |

## Substations and existing chargers (added 2026-10-13)

Rule since 2026-10-13: only URLs actually opened are listed as sources,
with access date and licence; anything not opened in this project's
sessions is marked. All REAL. Charger entries are CANDIDATE records.

| Dataset | Source / URL | Access date (UTC) | Licence | Coverage | File path | Rows / size | Cleaning applied | Notes |
|---|---|---|---|---|---|---|---|---|
| NEA annual report, FY 2024/2025 (PDF) | Nepal Electricity Authority, "A Year in Review, Fiscal Year 2024/2025", https://www.nea.org.np/uploads/shares/publication/77022320.pdf | 2026-10-13 10:35 | Not stated in the document; published by a public body. Facts cited with attribution; the PDF is not redistributed (kept out of git) | Nepal | `data/raw/nea/nea_a_year_in_review_fy2024-25.pdf` (not in git) | 5,863,401 bytes, 194 pages; server date 2025-10-16; sha256 `829af1cedc30a3574bd6a2efa5210718a0f9775a2d3929f9992d99df7edc4b99` | None. | Supports: the list, voltage ratios and capacities of existing grid substations (PDF p. 179-180), under-construction and planned substations (p. 185-187), "Singhdarbar (k3)" (p. 187), 62 NEA charging stations nationally (p. 13, 71). |
| Kathmandu Grid Division, existing grid substations | Read out of the PDF above by `scripts/build_substation_inventory.py` | 2026-10-13 10:37 | As above | NEA Kathmandu Grid Division (19 substations, 7 of them outside the valley) | `data/raw/nea/kathmandu_grid_division_existing_substations.csv` | 73 rows (one per transformer bank) | Text extraction only. Where the PDF has an empty cell, two numbers come out instead of three: "x -x" is read as a bank removed, "x x" as a new bank. Each row keeps its source text line and page. | Capacity columns are fiscal years 2080/81 and 2081/82 BS (2023/24 and 2024/25). No coordinates in the source. |
| Locality lookups for four substations and New Chabel | Nominatim (OpenStreetMap geocoder), https://nominatim.openstreetmap.org/search , queries stored in the file | 2026-10-13 10:37 | ODbL 1.0 (OSM data) | Five localities: Chabahil, Lainchaur, Teku, Singha Durbar, Mulpani | `data/raw/nea/nominatim_locality_lookups.json` | 5 queries | None; responses stored as returned. | A locality point is not the substation's position; see the confidence column of the inventory. |
| Substation inventory | Compiled by `scripts/build_substation_inventory.py` from the NEA table and `osm_study_area/power_substations.csv` | 2026-10-13 | Mixed: NEA facts with attribution; positions ODbL 1.0 | Kathmandu, Lalitpur, Bhaktapur districts | `data/compiled/substations.csv`, `substations_excluded.csv`, `substations_not_in_service.csv` | 18 used (12 NEA in service + 6 OSM only); 7 excluded; 12 not in service | Name matching by string similarity; OSM objects within 300 m merged; district by OSM polygon. | Location confidence: 6 NEA substations high, 2 medium, 4 low (Lainchour, Teku, K3, Mulpani: locality point only). The six OSM-only ones are not identified in the NEA table. The names of the 12 not-in-service entries were typed from the PDF and checked against its text. |
| NepalEVs district listings | nepalevs.com: https://nepalevs.com/ev-charging-in-kathmandu/ , https://nepalevs.com/ev-charging-in-lalitpur/ , https://nepalevs.com/ev-charging-in-bhaktapur/ | 2026-10-13 10:40 | No licence stated; robots.txt allows all; terms page empty. Station facts only (name, address, coordinates, connectors, operator), with attribution | The three pages list 35, 11 and 5 stations | `data/raw/chargers/nepalevs_kathmandu.json`, `..._lalitpur.json`, `..._bhaktapur.json` | 51 records | None; extracted fields stored as shown on the page. | Community-maintained directory: CANDIDATE records. Two of the 35 "Kathmandu" entries lie far outside the valley and are dropped by the district test. |
| ev-nepal.com Kathmandu listing | https://www.ev-nepal.com/ev-charging-stations-in-kathmandu | 2026-10-13 10:40 | No licence stated; robots.txt allows all. Station facts only, with attribution | One page, 51 stations (includes Lalitpur and Bhaktapur sites) | `data/raw/chargers/evnepal_kathmandu.json` | 51 records | None. | CANDIDATE records. No connector or operator fields on the list. |
| Six NEA stations in the valley | chargingstationsnepal.com station pages (community-maintained): https://chargingstationsnepal.com/station/0b719e40-5318-44fb-a2fc-71b516b60f3c (Police Club), `/e5588887-582b-4a82-b203-ccc2dca9f6e4` (Ratnapark), `/13695c0e-89a0-4f0a-8036-8bb37bfbfb2e` (Samakhushi), `/1c7c33a1-8e77-47ef-a840-6c779a536b45` (Balkhu), `/bc7aa76f-ad1c-4016-8f21-5878e080a36c` (Pulchowk), `/7f0a6733-d6c5-4d5a-abcc-d77e586a9ce0` (Kharipati) | 2026-10-13 11:45 | No licence stated; robots.txt allows all. Station facts only | Six pages | `data/raw/chargers/chargingstationsnepal_nea_*.json` | 6 records | None. | Secondary source for the coordinates. That these six are NEA's valley stations (launched 6 September 2023) comes from the Nepal Press list, https://english.nepalpress.com/2023/09/06/fast-charging-stations-come-into-operation-in-51-places-with-list/ , which was verified by the project's separate source check and NOT opened in the laptop sessions. |
| Charger inventory | Compiled by `scripts/build_charger_inventory.py` from OSM and the three listings above | 2026-10-13 | Mixed, see the rows above | Kathmandu, Lalitpur, Bhaktapur districts | `data/compiled/charger_sites.csv` (one row per site), `charger_records.csv` (every source record) | 74 sites from 108 records | Records within 100 m grouped into one site if from the same source, within 30 m, or similarly named; district and municipality by OSM polygon. | 20 sites confirmed by two or more sources, 54 single-source. None verified on the ground. Not used: evnewsnepal.com (robots.txt asks for permission before reuse). |

## References used for context (no data file)

Verified by the project's separate source check on 2026-10-13 and NOT
opened in the laptop sessions, unless a row says otherwise. They support
statements in `docs/decisions.md` and the reports; no dataset comes from them.

| Reference | URL | Supports |
|---|---|---|
| Kathmandupati (2022), "Electricity Distribution Regulations implemented: home meters now allowed for EV charging" (Nepali) | https://www.kathmandupati.com/news/electronis-news/208855/ | NEA supplies a transformer up to 200 kVA; above that the operator installs it |
| The Annapurna Express (3 Mar 2025), "NEA expands substations to boost power supply" | https://theannapurnaexpress.com/story/52578/ | Teku operating; Changunarayan built, awaiting commissioning |
| Spotlight Nepal (7 Oct 2026), "132 kV Matatirtha-Chobhar transmission line completed" | https://www.spotlightnepal.com/2026/10/07/132-kv-matatirthachobhar-transmission-line-completed/ | Chobhar not yet energised |
| NEA, A Year in Review, FY 2025/2026 | https://nea.org.np/uploads/shares/td_tender/A%20Year%20In%20Review%20Annual%20Report%202025_2026_compressed.pdf | Phutung completed (p. 4); Matatirtha-Chobhar status (p. 30) |
| Nepal Press (6 Sep 2023), "Fast-charging stations come into operation in 51 places (with list)" | https://english.nepalpress.com/2023/09/06/fast-charging-stations-come-into-operation-in-51-places-with-list/ | NEA launch date and station list by district (six in the valley) |
| The Rising Nepal (7 Sep 2023), "51 electric vehicle charging stations of NEA come into operation" | https://risingnepaldaily.com/news/32081 | 51 NEA stations; 142 kW per station |
| Meroauto (n.d.), NEA facilities for charging-station builders (Nepali) | https://www.meroauto.com/news/ev-charging-station-2/ | NEA's application asks for distance to the 11 kV line, distribution centre and substation |
| ISET-Nepal (2024), "Electric Mobility in Nepal" | https://isetnepal.org.np/wp-content/uploads/2024/11/Electric-Mobility_compressed.pdf | NEA charging energy sold, April 2022 to 15 December 2023 |
| myRepublica (21 May 2025), "EV charging stations reach 750 as demand grows" | https://myrepublica.nagariknetwork.com/news/ev-charging-stations-in-nepal-reaches-750-as-demand-grows-83-49.html | national station count, May 2025 |
| Fiscal Nepal (13 Oct 2025), "Nepal's EV charging infrastructure expands to 1,250 stations nationwide" | https://www.fiscalnepal.com/2025/10/13/22472/nepals-ev-charging-infrastructure-expands-to-1250-stations-nationwide/ | national station count, October 2025 |
| New Business Age (22 Apr 2024), "Electric vehicles consume six million units of electricity monthly" | https://newbusinessage.com/news/20785/electric-vehicles-consume-six-million-units-of-electricity-monthly/ | EV electricity consumption |
| Spotlight Nepal (20 Jan 2022), "NEA decides to allow vehicle charging stations in the individual household compound" | https://www.spotlightnepal.com/2022/01/20/nea-decides-allow-vehicle-charging-stations-individual-household-compound/ | title only checked by the source check |
| NEA, A Year in Review, FY 2023/2024 (opened on the laptop, 2026-10-13; not used) | https://www.nea.org.np/uploads/shares/annual_report/60896609.pdf | same substation table one year earlier (PDF p. 224) |

## Substation positions supplied by Avi (2026-10-13)

"Avi-supplied, Google Maps, 2026-10-13". Three Google Maps place links and
one pair of coordinates, sent by Avi for the four NEA substations that OSM
does not identify. The short links were resolved on the laptop on
2026-10-13 by following the redirect and reading the place pin (the `!3d`
and `!4d` values of the final URL). Google Maps content is not open data:
only the four coordinate pairs are kept, as positions supplied by the
author.

| Substation (NEA name) | What Avi sent | Google Maps place name | Resolved latitude, longitude | Check against the earlier locality point |
|---|---|---|---|---|
| Lainchour | https://maps.app.goo.gl/g83rkRTQzo7Mgyoy5 | Lainchaur Substation | 27.7180911, 85.3157972 | 159 m away |
| Teku | coordinates 27.6974 N, 85.3048 E | (none) | 27.6974, 85.3048 | 276 m away |
| K3 | https://maps.app.goo.gl/Jh7G6tSm8LHjqATs8 | K3 Electrical Substation | 27.7004024, 85.3237724 | 371 m away |
| Mulpani | https://maps.app.goo.gl/XhBUvhjHNaUrddpaA | Mulpani substation | 27.7130854, 85.3920856 | 482 m away |

Teku and K3 as supplied are 1.9 km apart: two separate sites. No OSM
substation lies within 1.2 km of any of the four points.

## Four-wheeler EV stock (added 2026-10-13)

| Dataset | Source / URL | Access date (UTC) | Licence | Coverage | File path | Rows / size | Cleaning applied | Notes |
|---|---|---|---|---|---|---|---|---|
| EVs registered by vehicle type, 2023 | ISET-Nepal (Dixit, A. et al., 2024), "Electric Mobility in Nepal", Table 1 "Number of ICEs and EVs in 2023" (PDF page 15), citing DoTM (2024). https://isetnepal.org.np/wp-content/uploads/2024/11/Electric-Mobility_compressed.pdf | 2026-10-13 14:07 (opened on the laptop) | Not stated in the document; figures cited with attribution. PDF not redistributed (kept out of git) | Nepal, national | `data/raw/iset/iset_electric_mobility_2024.pdf` (not in git); the four figures used are in `src/bass_diffusion.py` (`NEPAL_EV_FOUR_WHEELER_STOCK`) | 2,574,340 bytes, 49 pages; sha256 `4ea439dc343fe4cce6ba407687a091ac8823f13e7cb4f0ce2d839e0ff99d3477` | None. Four numbers copied from the table: taxis 500, cars 12,071, microbus/jeep/van 2,032, buses 102 (sum 14,705). | Supports the scale of the four-wheeler projection only. The table does not say whether "2023" is a calendar year or a fiscal-year end. Same table: motorcycles 18,004; three-wheelers 66,855 + 714; all EVs 100,278. Secondary source for DoTM data: DoTM's own table was not opened. |

## Method references added after the draft was graded (2026-10-13)

No data file comes from these. All were checked on 2026-10-13 by the cloud
source check in the project conversation, not opened from this laptop. The
verification status of each is stated as it was reported.

Verified through Crossref metadata for the DOI; the full text was NOT opened:

| Reference | DOI link |
|---|---|
| Wang, Y.-M., Luo, Y. and Hua, Z. (2008) 'On the extent analysis method for fuzzy AHP and its applications', European Journal of Operational Research, 186(2), 735-747. | https://doi.org/10.1016/j.ejor.2007.01.050 |
| Bass, F. M. (1969) 'A new product growth for model consumer durables', Management Science, 15(5), 215-227. | https://doi.org/10.1287/mnsc.15.5.215 |
| Deb, K., Pratap, A., Agarwal, S. and Meyarivan, T. (2002) 'A fast and elitist multiobjective genetic algorithm: NSGA-II', IEEE Transactions on Evolutionary Computation, 6(2), 182-197. | https://doi.org/10.1109/4235.996017 |
| Church, R. and ReVelle, C. (1974) 'The maximal covering location problem', Papers of the Regional Science Association, 32(1), 101-118. | https://doi.org/10.1007/BF01942293 |
| Nemhauser, G. L., Wolsey, L. A. and Fisher, M. L. (1978) 'An analysis of approximations for maximizing submodular set functions - I', Mathematical Programming, 14(1), 265-294. | https://doi.org/10.1007/BF01588971 |
| Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M. and Grunert da Fonseca, V. (2003) 'Performance assessment of multiobjective optimizers: an analysis and review', IEEE Transactions on Evolutionary Computation, 7(2), 117-132. | https://doi.org/10.1109/TEVC.2003.810758 |

Opened and checked by the cloud source check:

| Reference | Link | What was checked |
|---|---|---|
| Massiani, J. and Gohs, A. (2015) 'The choice of Bass model coefficients to forecast diffusion for innovative products: an empirical investigation for new automotive technologies', Research in Transportation Economics, 50, 17-28. | https://doi.org/10.1016/j.retrec.2015.06.003 ; working paper: https://iris.unive.it/handle/10278/3664720 | Section 3.1 and Tables 3 and 11 of the working paper give p = 0.01, 0.02 and 0.025 and q = 0.4 from Becker et al. (2009). These are the values in `src/bass_diffusion.py`. |
| Mashhoodi, B., van Timmeren, A. and van der Blij, M. (2021) 'The two and half minute walk: fast charging of electric vehicles and the economic value of walkability', Environment and Planning B, 48(4), 638-654. | https://doi.org/10.1177/2399808319885383 | Abstract only. Used in support of the 500 m walking radius. |
| Nepal Auto Trader (2025) 'EVs Take Over Kathmandu with More Than 50% of Total Vehicle Registration in FY 2081/82'. | https://www.nepalautotrader.com/blog/evs-take-over-kathmandu-with-more-than-50-of-total-vehicle-registration-in-fy-208182 | Ekantakuna office, FY 2081/82: 15,657 EVs out of 27,608 new registrations. A secondary source; not used as a model input. |

Buckley (1985), the source of the weighting method now used, is not in the
list above and has not been verified by anyone yet.

## WorldPop totals checked against the raster (2026-10-14)

Summed directly from `npl_ppp_2020_UNadj_constrained.tif` (pixel centres,
nodata -99999 dropped): Nepal 25,281,031; study-area box 5,699,602;
Kathmandu district 4,837,086; Lalitpur 477,154; Bhaktapur 302,024; union of
the 21 municipalities 5,616,265 (no pixel falls in two municipalities). The
400 m grid holds 5,614,919, so the loader neither double-counts nor loses
people. The raster itself puts far more people in Kathmandu district than
the 2021 census is believed to (about 2.0 million; census not yet opened or
verified) and fewer in Lalitpur and Bhaktapur. Open question for Avi:
whether to rescale the raster to census totals by district or municipality.

## 2021 census population by local level (added 2026-10-14)

- File: `data/raw/census/Indv01_PopulationBySex.csv` (68,981 bytes,
  SHA-256 4639cc12343c4c75e02ff467acc2e0d660dcbe25105e5891c6639b25864fc181).
- Source: National Statistics Office (NSO), Nepal, National Population and
  Housing Census 2021, census dataset table Indv01 "Population by sex".
  Downloaded from
  https://censusresults.nsonepal.gov.np/files/longform-dataset/Indv01_PopulationBySex.csv
  (linked from https://censusresults.nsonepal.gov.np/downloads/census-dataset),
  accessed 2026-10-14; server Last-Modified 2026-03-04. Both URLs were opened
  from this laptop. censusnepal.cbs.gov.np did not respond.
- Licence: not stated on the download page (to check).
- Contents: one row per province, district and local level, with households,
  total, male, female, household size, sex ratio, growth rate and density.
  Each district also has an "INSTITUTIONAL" row (people counted in
  institutions, not assigned to a local level): Kathmandu 47,032, Bhaktapur
  5,072, Lalitpur 8,356.
- Totals: Kathmandu 2,041,587, Lalitpur 551,667, Bhaktapur 432,132 (the
  three: 3,025,386). No cleaning applied; not yet read by the code.

### Census rescaling of WorldPop (2026-10-14)

- Method: see docs/decisions.md (2026-10-14). The code is `census_targets` and
  `population_layer` in `src/real_data.py`. The match table is
  `data/compiled/census_municipality_match.csv`.
- Licence: no licence or terms-of-use page was found. The census dataset page
  (https://censusresults.nsonepal.gov.np/downloads/census-dataset, opened
  2026-10-14) shows only "Copyright © National Statistics Office 2023". Its
  page data names "Terms of Use" and "Copyright Policy", but no link to
  either could be found (/terms-of-use and /copyright-policy return 404).
  The homepage https://nsonepal.gov.np/ (opened) states no licence. To cite as
  NSO (2023) and, if needed, to ask NSO for permission.

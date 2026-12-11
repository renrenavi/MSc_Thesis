# Fair and Efficient Siting of EV Fast-Charging Stations in the Kathmandu Valley

Code and compiled data for the MSc thesis *Fair and Efficient Siting of EV Fast-Charging Stations in the Kathmandu Valley: A Fuzzy AHP and NSGA-II Approach* (MSc Data Science & Computational Intelligence, Softwarica College of IT & E-Commerce in academic partnership with Coventry University).

The model scores 100 m grid cells for charger suitability with fuzzy AHP weights from an expert panel, then uses NSGA-II to trade demand coverage against fairness between the Valley's 21 municipalities (Gini of municipal coverage rates), subject to a 2.5 km grid-access limit around NEA substations.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | Fuzzy AHP (Buckley), NSGA-II with repair step, siting problem, real-data loader, Bass diffusion, geometry helpers |
| `run_pipeline.py`, `run_final.py` | Main pipeline and the final 100 m run |
| `phase4_temporal.py` ... `phase8_plausibility.py` | Growth scenarios, baselines and sensitivity, selection frequency, statistics, plausibility check |
| `scripts/` | Data fetching (OSM via Geofabrik, WorldPop, boundaries), charger and substation inventories, expert weight aggregation, report figures |
| `validation_harness/` | Synthetic-data tests with known answers |
| `tests/` | Unit tests for the real-data loader, with small fixtures |
| `data/SOURCES.md` | Every dataset with URL, access date, licence and checks |
| `data/compiled/` | Charger inventory (74 sites from 108 records), substations, census matching, weight sets, combined expert weights |
| `data/expert_ahp/` | Anonymised pairwise judgements of experts E1, E2, E3 and E5 (E4 excluded, CR above 0.10), reported with the experts' permission |
| `outputs/final_100m/` | Results of the final run (four-expert weights, 100 m grid) |

Raw inputs (OSM extract, WorldPop raster, census table, NEA report) are not stored here because of their size and licences. They can be re-created with the scripts in `scripts/`, as described in `data/SOURCES.md`.

## Running

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python scripts/fetch_osm_geofabrik.py      # then the other fetch_* scripts
python run_final.py                        # final run; one front takes about 5 minutes
python validation_harness/run_all.py       # synthetic-data checks
python -m pytest tests
```

## Licence

Code: MIT (`LICENSE`). Charger inventory and other outputs: CC BY 4.0, with OpenStreetMap-derived parts under the ODbL; see `DATA-LICENSE.md`.

## Data credits

OpenStreetMap data © OpenStreetMap contributors (ODbL 1.0). Population: WorldPop 2020 (CC BY 4.0), rescaled to the 2021 National Population and Housing Census (National Statistics Office, Nepal). Substations: Nepal Electricity Authority, *A Year in Review FY2024/25*. Charger records: OpenStreetMap, nepalevs.com, ev-nepal.com and chargingstationsnepal.com.

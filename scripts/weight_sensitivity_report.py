"""
weight_sensitivity_report.py
----------------------------
What do the runs under different weight sets agree on? Reads the outputs of
run_pipeline.py (and phase8_plausibility.py where present) for each set and
writes <first dir>/weight_sensitivity.json and .csv:

  per set   eligible sites, front coverage and Gini range, the compromise
            solution (coverage, residents covered, Gini, stations in Kathmandu
            Metropolitan City), today's 74 sites against the front, and the
            plausibility headline;
  overlap   the compromise layouts' shared stations, pairwise and under all
            sets; the stations that appear in every set's front.

Usage: python scripts/weight_sensitivity_report.py name=outputs/dir [name=dir ...]
"""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from geo_utils import wgs84_to_utm45n  # noqa: E402

KMC = "Kathmandu Metropolitan City"


def to_lonlat(x, y):
    """Inverse of wgs84_to_utm45n by Newton's method (vectorised)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    lon, lat = np.full(x.shape, 85.33), np.full(x.shape, 27.70)
    for _ in range(20):
        fx, fy = wgs84_to_utm45n(lon, lat)
        h = 1e-6
        ax, ay = wgs84_to_utm45n(lon + h, lat)
        bx, by = wgs84_to_utm45n(lon, lat + h)
        j11, j21, j12, j22 = (ax - fx) / h, (ay - fy) / h, (bx - fx) / h, (by - fy) / h
        det = j11 * j22 - j12 * j21
        rx, ry = x - fx, y - fy
        lon, lat = lon + (j22 * rx - j12 * ry) / det, lat + (-j21 * rx + j11 * ry) / det
    return lon, lat


def describe(name, d):
    r = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(d / "compromise_sites.csv")
    c = r["zone_coverage_rates"]["compromise"]
    out = dict(set=name, label=r["data_type"], weights=r["fuzzy_ahp_mean_weights"],
               eligible_sites=r["n_eligible_sites"], front_size=r["pareto_front_size"],
               coverage_range_pct=r["coverage_range_pct"], gini_range=r["gini_range"],
               compromise=dict(coverage_pct=c["demand_coverage_pct"], residents_covered_pct=c["population_coverage_pct"],
                               gini=c["gini_of_demand_rates"], n_stations=int(len(comp)),
                               stations_in_kmc=int((comp.zone == KMC).sum())),
               existing_sites=r.get("existing_sites"))
    p8 = d / "plausibility_summary.json"
    if p8.exists():
        s = json.loads(p8.read_text(encoding="utf-8"))["permutation_tests"]
        out["plausibility_without_redundancy"] = {
            pool: dict(n=v["n_sites_in_pool"], observed=v["mean"]["observed"], random=v["mean"]["random_mean"],
                       z=v["mean"]["standardised_effect"], percentile=v["mean"]["percentile"],
                       p=v["mean"]["p_one_sided"])
            for pool, v in s["without_redundancy"]["pools"].items() if pool in ("all_study_area", "eligible")}
    return out, set(comp.cell_index), pd.read_csv(d / "pareto_front_sites.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="name=output_dir")
    ap.add_argument("--cell-size", type=int, default=None, help="for the record only")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)

    rows, comp, fronts = [], {}, {}
    for name, d in runs.items():
        row, comp[name], fronts[name] = describe(name, Path(d))
        rows.append(row)

    names = list(runs)
    pairwise = {f"{a} & {b}": dict(shared=len(comp[a] & comp[b]),
                                   jaccard=round(len(comp[a] & comp[b]) / len(comp[a] | comp[b]), 3))
                for a, b in itertools.combinations(names, 2)}
    in_all_comp = set.intersection(*comp.values())
    in_all_fronts = set.intersection(*(set(f.cell_index) for f in fronts.values()))

    # where those sites are; share of each front's solutions that use them
    ref = pd.concat(fronts.values()).drop_duplicates("cell_index").set_index("cell_index")
    sites = []
    for i in sorted(in_all_fronts):
        lon, lat = to_lonlat([ref.loc[i, "x_utm45n_m"]], [ref.loc[i, "y_utm45n_m"]])
        share = {n: round(f[f.cell_index == i].solution.nunique() / f.solution.nunique(), 3) for n, f in fronts.items()}
        sites.append(dict(cell_index=int(i), lat=round(float(lat[0]), 5), lon=round(float(lon[0]), 5),
                          municipality=ref.loc[i, "zone"], in_every_compromise=bool(i in in_all_comp),
                          share_of_front_solutions=share))

    first = Path(runs[names[0]])
    summary = dict(note="Weight sensitivity: one front per weight set, same layers and settings.",
                   grid_cell_size_m=args.cell_size, sets=rows,
                   compromise_overlap=dict(pairwise=pairwise, in_all_sets=len(in_all_comp)),
                   sites_in_every_front=dict(n=len(in_all_fronts), sites=sites))
    (first / "weight_sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(first / "weight_sensitivity_sites.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell_index", "lat", "lon", "municipality", "in_every_compromise",
                    *[f"share_of_front_{n}" for n in names]])
        for s in sites:
            w.writerow([s["cell_index"], s["lat"], s["lon"], s["municipality"], int(s["in_every_compromise"]),
                        *[s["share_of_front_solutions"][n] for n in names]])
    for r in rows:
        c = r["compromise"]
        print(f"{r['set']:18s} eligible {r['eligible_sites']:6d}  coverage {r['coverage_range_pct'][0]:.1f}-"
              f"{r['coverage_range_pct'][1]:.1f}%  Gini {r['gini_range'][0]:.3f}-{r['gini_range'][1]:.3f}  "
              f"compromise {c['coverage_pct']:.1f}% / residents {c['residents_covered_pct']:.1f}% / "
              f"Gini {c['gini']:.3f} / KMC {c['stations_in_kmc']}")
    print("compromise overlap:", pairwise, "| in all:", len(in_all_comp))
    print(f"sites in every front: {len(in_all_fronts)}")
    print(f"Wrote {first / 'weight_sensitivity.json'} and weight_sensitivity_sites.csv")


if __name__ == "__main__":
    main()

"""
run_pipeline.py
----------------
End-to-end run of the Fuzzy AHP + NSGA-II siting pipeline. By default it
runs on SYNTHETIC placeholder data (see src/synthetic_data.py for exactly
what's fake and why); `--data real` runs it on the real layers built by
src/real_data.py from data/raw (the Fuzzy AHP weights are placeholders
either way, so a real-data run is still not a finding). This exists to prove the algorithmic core -- Chang's extent
analysis, Monte Carlo uncertainty propagation, and NSGA-II -- is
correctly implemented and runs end-to-end, before real Kathmandu Valley
data is substituted in.

To swap in real data later: run scripts/fetch_osm_data.py and
scripts/fetch_worldpop.py on a machine with normal internet access,
then replace the calls to synthetic_data.* below with loaders that read
the resulting files into the same shapes (xs, ys arrays in EPSG:32645
metres; criterion_layers dict of (n_cells,) arrays in [0,1]). Nothing in
fuzzy_ahp.py, nsga2.py, or siting_problem.py needs to change.
"""

import argparse
import sys
import time
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import real_data
import run_setup
import zone_report
import fuzzy_ahp
import siting_problem
import validation as val
from nsga2 import run_robust

OUT_DIR = "outputs"
# What the siting layers are. Written into every output (CLAUDE.md rule 2);
# change it together with the data loader, never on its own.
DATA_TYPE = "SYNTHETIC"


def _peak_memory_mb():
    """Peak memory of this process in MB, or None if it cannot be read."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if info(get_process(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / 1e6, 1)
    except Exception:
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, 1)
    except Exception:
        return None


def main():
    global OUT_DIR, DATA_TYPE
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    run_setup.add_arguments(ap)
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 70)
    print("KATHMANDU VALLEY EV CHARGING SITING -- PIPELINE RUN")
    print("=" * 70)

    # ---------- 1. candidate sites + layers ----------
    ctx = run_setup.prepare(args)
    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    use_real, label = ctx.use_real, ctx.label      # label: what every figure title and message says about the data
    OUT_DIR, DATA_TYPE = ctx.out_dir, ctx.data_type
    n_cells = len(xs)
    print(f"*** {label.upper()} ***")
    if use_real:
        print(f"*** {ctx.note} ***")
    print(f"\n[1/5] Candidate grid: {n_cells} cells "
          f"({siting_problem.GRID_CELL_SIZE_M:.0f} m; final runs are to use "
          f"{siting_problem.FINAL_GRID_CELL_SIZE_M:.0f} m); optimiser budget: "
          f"{siting_problem.NSGA_GENERATIONS} generations ({'final' if ctx.final else 'development'}).")
    criterion_layers = layers["criterion_layers"]

    # ---------- 2. Fuzzy AHP: Monte Carlo weights ----------
    print(f"\n[2/5] Fuzzy AHP -- {fuzzy_ahp.DEFAULT_WEIGHT_METHOD} method, 1000-iteration Monte Carlo...")
    weight_samples, mean_w, std_w = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    for c, m, s in zip(fuzzy_ahp.CRITERIA, mean_w, std_w):
        print(f"    {c:22s}  weight = {m:.3f}  (std {s:.3f})")

    mean_suit, std_suit, p10, p90 = fuzzy_ahp.suitability_surface(criterion_layers, weight_samples)
    print(f"    suitability surface: mean={mean_suit.mean():.3f}, "
          f"avg uncertainty (std)={std_suit.mean():.3f}")

    # ---------- 3. build the siting problem ----------
    demand_weight = ctx.demand()
    # zones: real municipalities on real data (set by run_setup), the box grid otherwise
    problem = siting_problem.build_problem(xs, ys, demand_weight, mean_suit, layers["grid_dist_m"])
    n_elig = len(problem["elig_idx"])
    sanity = None
    if use_real:
        sanity = real_data.sanity_report(layers, xs, ys, demand_weight, problem["elig_idx"], OUT_DIR)
        z = sanity["zones"]
        print(f"    zones: {z['n_zones']} municipalities; {z['zones_with_zero_demand']} with zero demand; "
              f"{z['zones_with_no_eligible_site']} with no eligible site")
    print(f"\n[3/5] Candidate pre-filtering: {n_elig}/{n_cells} sites eligible "
          f"(within the {siting_problem.GRID_PROXIMITY_PROXY_M / 1000:g} km grid-proximity proxy AND "
          f"suitability >= {siting_problem.SUITABILITY_PERCENTILE_FLOOR}th percentile).")

    # ---------- 4. NSGA-II ----------
    print(f"\n[4/5] NSGA-II: budget {siting_problem.K_MIN}-{siting_problem.K_MAX} stations, "
          f"{siting_problem.SERVICE_RADIUS_M:.0f}m service radius, "
          f"{siting_problem.MIN_SPACING_M:.0f}m min spacing...")

    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    # per the Phase 5 validation finding (see phase5_validation.py / README):
    # a single unseeded run under-converges on the coverage-maximising
    # corner for a problem this size, so we seed a second run with a
    # greedy max-coverage heuristic and merge both into one front.
    seeds = val.coverage_seeds(problem)
    greedy, exact = seeds["greedy"], seeds["exact"]
    print(f"    (seeding NSGA-II with a greedy max-coverage baseline: "
          f"{greedy['coverage_pct']:.1f}% coverage, gini={greedy['gini']:.3f})")
    if exact is not None:
        print(f"    (and with the integer-programme coverage solution: {exact['coverage_pct']:.1f}% coverage, "
              f"{'proven optimal' if exact['proven_optimal'] else 'time limit reached, not proven optimal'})")
    result = run_robust(n_elig, evaluate_fn, repair_fn,
                         heuristic_individual=seeds["individuals"],
                         pop_size=siting_problem.NSGA_POP_SIZE,
                         n_generations=siting_problem.NSGA_GENERATIONS, init_fn=init_fn)

    pareto_obj = result["pareto_objectives"]
    coverage_pct = -pareto_obj[:, 0] * 100
    gini_vals = pareto_obj[:, 1]
    order = np.argsort(coverage_pct)
    coverage_pct, gini_vals = coverage_pct[order], gini_vals[order]
    pareto_individuals = [result["pareto_individuals"][i] for i in order]

    print(f"\n    Pareto front: {len(coverage_pct)} non-dominated configurations")
    print(f"    coverage range: {coverage_pct.min():.1f}% - {coverage_pct.max():.1f}%")
    print(f"    gini range:     {gini_vals.min():.3f} - {gini_vals.max():.3f}")

    # ---------- 5. outputs ----------
    print(f"\n[5/5] Writing outputs to {OUT_DIR}/ ...")
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    # Pareto front plot
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(coverage_pct, gini_vals, "o-", color="#2A6F97", markersize=5)
    ax.set_xlabel("Demand coverage (%)")
    ax.set_ylabel("Gini coefficient of zone coverage (lower = more equitable)")
    ax.set_title(f"Pareto front: coverage vs. equity trade-off\n({label})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/pareto_front.png", dpi=140)
    plt.close(fig)

    # Map-style plot of one balanced compromise solution
    mid_idx = len(coverage_pct) // 2
    chosen = pareto_individuals[mid_idx]
    selected_site_idx = problem["elig_idx"][np.where(chosen == 1)[0]]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(xs, ys, c=mean_suit, cmap="YlGn", s=6, alpha=0.6, label="suitability")
    ax.scatter(xs[selected_site_idx], ys[selected_site_idx], c="crimson", s=45,
               marker="^", edgecolor="black", linewidth=0.5,
               label=f"selected stations (n={len(selected_site_idx)})")
    ax.scatter(*layers["existing_stations_xy"], c="black", s=25, marker="x",
               label="existing stations (compiled inventory, candidates)" if use_real else "existing stations (synthetic)")
    ax.set_title(f"Compromise Pareto solution: {coverage_pct[mid_idx]:.1f}% coverage, "
                 f"gini={gini_vals[mid_idx]:.3f}\n({label})")
    ax.set_xlabel("UTM 45N easting (m)")
    ax.set_ylabel("UTM 45N northing (m)")
    ax.legend(loc="upper right", fontsize=8)
    plt.colorbar(sc, ax=ax, label="mean suitability")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/compromise_solution_map.png", dpi=140)
    plt.close(fig)

    # coverage rate of every zone, for both ends of the front and the middle
    zone_rates = zone_report.write_report(pareto_individuals, coverage_pct, gini_vals, problem,
                                          np.asarray(layers["population_raw"], dtype=float), xs, ys, OUT_DIR,
                                          label, DATA_TYPE, zone_names=layers.get("zone_names"))

    # save numeric results; every row carries its data type, and the run
    # settings behind the file are in run_summary.json next to it
    import csv
    with open(f"{OUT_DIR}/pareto_front.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["coverage_pct", "gini", "n_stations", "data_type"])
        for c, g, ind in zip(coverage_pct, gini_vals, pareto_individuals):
            writer.writerow([repr(float(c)), repr(float(g)), int(ind.sum()), DATA_TYPE])
    # every front solution's stations, for comparisons between runs
    with open(f"{OUT_DIR}/pareto_front_sites.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["solution", "coverage_pct", "gini", "cell_index", "x_utm45n_m", "y_utm45n_m", "zone",
                         "data_type"])
        names, zid = layers.get("zone_names"), layers.get("zone_id")
        for k, (c, g, ind) in enumerate(zip(coverage_pct, gini_vals, pareto_individuals)):
            for i in problem["elig_idx"][np.where(ind == 1)[0]]:
                zone = names[zid[i]] if names is not None and zid is not None and zid[i] >= 0 else ""
                writer.writerow([k, f"{c:.4f}", f"{g:.4f}", int(i), f"{xs[i]:.1f}", f"{ys[i]:.1f}", zone, DATA_TYPE])
    # today's sites scored on the same demand and zones, against the front
    ex_x, ex_y = layers["existing_stations_xy"]
    ex_cov, ex_gini = val.coverage_and_gini_for_points(ex_x, ex_y, xs, ys, demand_weight,
                                                       problem["zone_id"], problem["n_zones"])
    existing = dict(n_sites=int(len(ex_x)), coverage_pct=float(ex_cov), gini=float(ex_gini),
                    dominated_by_front=bool(np.any((coverage_pct >= ex_cov) & (gini_vals <= ex_gini)
                                                   & ((coverage_pct > ex_cov) | (gini_vals < ex_gini)))))
    print(f"    today's {len(ex_x)} sites: coverage {ex_cov:.1f}%, Gini {ex_gini:.3f}, "
          f"dominated by the front: {existing['dominated_by_front']}")
    # the stations of the compromise layout, so other analyses can refer to them
    zone_id, names = layers.get("zone_id"), layers.get("zone_names")
    with open(f"{OUT_DIR}/compromise_sites.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_index", "x_utm45n_m", "y_utm45n_m", "zone", "data_type"])
        for i in selected_site_idx:
            zone = names[zone_id[i]] if names is not None and zone_id is not None else ""
            writer.writerow([int(i), f"{xs[i]:.1f}", f"{ys[i]:.1f}", zone, DATA_TYPE])

    summary = {
        "note": ctx.note,
        "weights_source": ctx.run_record["weights"],
        "data_type": DATA_TYPE,
        "grid_cell_size_m": float(siting_problem.GRID_CELL_SIZE_M),
        "demand_weighting": siting_problem.demand_weighting_record(),
        "gini_excludes_empty_zones": bool(siting_problem.GINI_EXCLUDE_EMPTY_ZONES),
        "optimiser": {"method": "run_robust (unseeded + greedy-seeded NSGA-II, merged)",
                      "budget": ctx.run_record["optimiser_budget"]["setting"],
                      "pop_size": siting_problem.NSGA_POP_SIZE,
                      "n_generations": siting_problem.NSGA_GENERATIONS, "seed": 42,
                      "seeded_with": ["greedy max-coverage"] + (["exact coverage optimum (ILP)"] if exact else []),
                      "initial_population": "siting_problem.random_individual"},
        "n_candidate_cells": int(n_cells),
        "n_eligible_sites": int(n_elig),
        "fuzzy_ahp_method": fuzzy_ahp.DEFAULT_WEIGHT_METHOD,
        "fuzzy_ahp_weights_status": fuzzy_ahp.ACTIVE_LABEL or "PLACEHOLDER comparisons, not from an expert elicitation",
        "fuzzy_ahp_fixed_weights": fuzzy_ahp.FIXED_WEIGHTS is not None,
        "fuzzy_ahp_weights_by_method_unperturbed": (
            None if fuzzy_ahp.FIXED_WEIGHTS is not None else fuzzy_ahp.weights_by_method()),
        "fuzzy_ahp_mean_weights_chang_monte_carlo": None if fuzzy_ahp.FIXED_WEIGHTS is not None else {
            c: float(w) for c, w in zip(fuzzy_ahp.CRITERIA, fuzzy_ahp.monte_carlo_weights(method="chang")[1])},
        "fuzzy_ahp_consistency_of_matrix_used": (
            None if fuzzy_ahp.FIXED_WEIGHTS is not None else fuzzy_ahp.consistency_ratio(fuzzy_ahp.build_fuzzy_matrix())),
        "fuzzy_ahp_mean_weights": {c: float(w) for c, w in zip(fuzzy_ahp.CRITERIA, mean_w)},
        "fuzzy_ahp_weight_std": {c: float(w) for c, w in zip(fuzzy_ahp.CRITERIA, std_w)},
        "greedy_baseline": {"coverage_pct": float(greedy["coverage_pct"]), "gini": float(greedy["gini"])},
        "exact_coverage_optimum": ({"coverage_pct": float(exact["coverage_pct"]), "gini": float(exact["gini"]),
                                    "proven_optimal": exact["proven_optimal"],
                                    "status": ("proven optimal" if exact["proven_optimal"] else
                                               "solver time limit reached: best solution it found, NOT the optimum")}
                                   if exact else None),
        "hypervolume": float(val.hypervolume_2d(coverage_pct, gini_vals)),
        "pareto_front_size": int(len(coverage_pct)),
        "coverage_range_pct": [float(coverage_pct.min()), float(coverage_pct.max())],
        "gini_range": [float(gini_vals.min()), float(gini_vals.max())],
        "equity_zones": ctx.run_record["equity_zones"],
        "real_data": ({"layers": layers["info"], "sanity_checks": sanity} if use_real else None),
        "grid_proximity_proxy": ctx.run_record["grid_proximity_proxy"],
        "equity_objective": ("Gini of each zone's DEMAND coverage rate (covered demand / zone demand); zones with "
                             "zero demand are left out, zones that cannot be reached count at 0"),
        "zone_coverage_rates": zone_rates,
        "existing_sites": existing,
        "runtime_seconds": round(time.time() - t0, 1),
        "peak_memory_mb": _peak_memory_mb(),
    }
    with open(f"{OUT_DIR}/run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nDone in {summary['runtime_seconds']}s.")


if __name__ == "__main__":
    main()

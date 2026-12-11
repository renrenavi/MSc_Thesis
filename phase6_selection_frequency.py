"""
phase6_selection_frequency.py
-----------------------------
How often is each site chosen? (roadmap item 3.1, first version)

One Pareto front gives one set of answers, and the sensitivity analysis
showed that very different station sets can score almost the same. A
single list of "optimal sites" is therefore not a robust result. This
script instead counts, for every candidate site, how often it is chosen:

  across seeds      the base problem optimised with run_robust under
                    N_SEEDS different random seeds
  across scenarios  the base problem plus the sensitivity variants
                    (service radius, station budget, suitability floor,
                    demand split), one run each

For each run, a site's score is the share of that run's Pareto solutions
that contain it. The scores are then averaged over the runs of each group.
A second, simpler measure is also saved: the share of runs in which the
site appears in at least one Pareto solution.

Not yet included: re-running under sampled Fuzzy AHP weight sets, which is
the full version of roadmap item 3.1.

Still running on SYNTHETIC placeholder layers -- see synthetic_data.py.
Outputs: outputs/site_selection_frequency.csv, .png and _summary.json.
"""

import csv
import json
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import argparse
import run_setup
import fuzzy_ahp
import siting_problem
import validation as val
from nsga2 import run_robust

OUT_DIR = "outputs"
DATA_TYPE = "SYNTHETIC"
N_SEEDS = 10
POP_SIZE, N_GENERATIONS = siting_problem.NSGA_POP_SIZE, siting_problem.NSGA_GENERATIONS


def pareto_site_shares(problem, n_cells, seed):
    """Optimise one problem; return, per grid cell, the share of Pareto
    solutions that place a station there (0 for cells never chosen)."""
    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    seeds = val.coverage_seeds(problem)
    result = run_robust(len(problem["elig_idx"]), evaluate_fn, repair_fn,
                        heuristic_individual=seeds["individuals"], pop_size=POP_SIZE,
                        n_generations=N_GENERATIONS, seed=seed, init_fn=init_fn)
    front = np.array(result["pareto_individuals"])           # (n_solutions, n_eligible)
    share = np.zeros(n_cells)
    share[problem["elig_idx"]] = front.mean(axis=0)
    return share, len(front)


def main():
    global OUT_DIR, DATA_TYPE, N_GENERATIONS
    ap = argparse.ArgumentParser(description="Phase 6: how often each site is chosen")
    run_setup.add_arguments(ap)
    args = ap.parse_args()
    t0 = time.time()
    print("=" * 70)
    print("PHASE 6: SITE SELECTION FREQUENCY")
    print("=" * 70)
    ctx = run_setup.prepare(args)
    OUT_DIR, DATA_TYPE, label = ctx.out_dir, ctx.data_type, ctx.label
    N_GENERATIONS = siting_problem.NSGA_GENERATIONS
    print(f"*** {label.upper()} ***")

    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    weight_samples, _, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    mean_suit, _, _, _ = fuzzy_ahp.suitability_surface(layers["criterion_layers"], weight_samples)
    pop_n, poi_n = ctx.pop_n, ctx.poi_n
    base_w = siting_problem.DEMAND_WEIGHT_POPULATION
    n_cells = len(xs)

    def build(w_pop=base_w):
        demand = w_pop * pop_n + (1 - w_pop) * poi_n
        return siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])

    # ---------- across seeds ----------
    print(f"\n[1/2] Base problem under {N_SEEDS} seeds...")
    base_problem = build()
    eligible = np.zeros(n_cells, dtype=bool)
    eligible[base_problem["elig_idx"]] = True
    seed_shares = []
    for seed in range(N_SEEDS):
        share, n_sol = pareto_site_shares(base_problem, n_cells, seed)
        seed_shares.append(share)
        print(f"    seed {seed}: {n_sol} Pareto solutions, {int((share > 0).sum())} distinct sites used")
    seed_shares = np.array(seed_shares)

    # ---------- across scenarios ----------
    print("\n[2/2] Sensitivity scenarios (one run each)...")
    base = dict(SERVICE_RADIUS_M=siting_problem.SERVICE_RADIUS_M, K_MAX=siting_problem.K_MAX,
                SUITABILITY_PERCENTILE_FLOOR=siting_problem.SUITABILITY_PERCENTILE_FLOOR)
    scenarios = [("base", {}, base_w),
                 ("service_radius_400", dict(SERVICE_RADIUS_M=400.0), base_w),
                 ("service_radius_600", dict(SERVICE_RADIUS_M=600.0), base_w),
                 ("k_max_30", dict(K_MAX=30), base_w),
                 ("k_max_50", dict(K_MAX=50), base_w),
                 ("suitability_floor_20", dict(SUITABILITY_PERCENTILE_FLOOR=20), base_w),
                 ("suitability_floor_60", dict(SUITABILITY_PERCENTILE_FLOOR=60), base_w),
                 ("demand_split_0.5", {}, 0.5),
                 ("demand_split_1.0", {}, 1.0)]
    scen_shares, scen_names = [], []
    for name, overrides, w_pop in scenarios:
        for k, v in overrides.items():
            setattr(siting_problem, k, v)
        try:
            share, n_sol = pareto_site_shares(build(w_pop), n_cells, seed=42)
        finally:
            for k, v in base.items():
                setattr(siting_problem, k, v)
        scen_shares.append(share)
        scen_names.append(name)
        print(f"    {name:22s}: {n_sol} Pareto solutions, {int((share > 0).sum())} distinct sites used")
    scen_shares = np.array(scen_shares)

    freq_seeds = seed_shares.mean(axis=0)
    any_seeds = (seed_shares > 0).mean(axis=0)
    freq_scen = scen_shares.mean(axis=0)
    any_scen = (scen_shares > 0).mean(axis=0)

    # ---------- outputs ----------
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/site_selection_frequency.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_index", "x_utm45n_m", "y_utm45n_m", "eligible_in_base_problem",
                         "mean_share_of_pareto_solutions_across_seeds", "share_of_seeds_chosen_at_least_once",
                         "mean_share_of_pareto_solutions_across_scenarios",
                         "share_of_scenarios_chosen_at_least_once", "data_type"])
        for i in np.where((any_seeds > 0) | (any_scen > 0) | eligible)[0]:
            writer.writerow([int(i), f"{xs[i]:.1f}", f"{ys[i]:.1f}", int(eligible[i]),
                             f"{freq_seeds[i]:.4f}", f"{any_seeds[i]:.2f}",
                             f"{freq_scen[i]:.4f}", f"{any_scen[i]:.2f}", DATA_TYPE])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    for ax, freq, title in ((axes[0], freq_seeds, f"across {N_SEEDS} seeds (base problem)"),
                            (axes[1], freq_scen, f"across {len(scenarios)} sensitivity scenarios")):
        ax.scatter(xs, ys, c="#EEEEEE", s=5, marker="s")
        used = freq > 0
        sc = ax.scatter(xs[used], ys[used], c=freq[used], cmap="viridis", s=16, marker="s", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("UTM 45N easting (m)")
        ax.set_aspect("equal")
        plt.colorbar(sc, ax=ax, label="mean share of Pareto solutions containing the site", shrink=0.8)
    axes[0].set_ylabel("UTM 45N northing (m)")
    fig.suptitle(f"How often each site is chosen ({label})")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/site_selection_frequency.png", dpi=140)
    plt.close(fig)

    def describe(freq, any_share):
        used = int((any_share > 0).sum())
        return dict(sites_chosen_at_least_once=used,
                    sites_in_every_run=int((any_share >= 1.0).sum()),
                    sites_with_mean_share_at_least_0_5=int((freq >= 0.5).sum()),
                    sites_with_mean_share_at_least_0_9=int((freq >= 0.9).sum()),
                    sites_with_mean_share_below_0_1=int(((freq > 0) & (freq < 0.1)).sum()))

    summary = {
        "note": ctx.note,
        "equity_zones": ctx.run_record["equity_zones"],
        "data_type": DATA_TYPE,
        "grid_cell_size_m": float(siting_problem.GRID_CELL_SIZE_M),
        "demand_weighting": siting_problem.demand_weighting_record(),
        "optimiser": {"method": "run_robust", "pop_size": POP_SIZE, "n_generations": N_GENERATIONS,
                      "seeded_with": ["greedy max-coverage", "exact coverage optimum (ILP)"]},
        "n_candidate_cells": int(n_cells),
        "n_eligible_sites_base": int(eligible.sum()),
        "stations_per_solution": f"{siting_problem.K_MIN}-{siting_problem.K_MAX}",
        "across_seeds": {"n_runs": N_SEEDS, **describe(freq_seeds, any_seeds)},
        "across_scenarios": {"n_runs": len(scenarios), "scenarios": scen_names, **describe(freq_scen, any_scen)},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(f"{OUT_DIR}/site_selection_frequency_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("across_seeds", "across_scenarios", "runtime_seconds")}, indent=2))
    print(f"\nWrote outputs to {OUT_DIR}/: site_selection_frequency.csv, .png, _summary.json")


if __name__ == "__main__":
    main()

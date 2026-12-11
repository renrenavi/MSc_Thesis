"""
phase5_validation.py
---------------------
Thesis Section 9 / Objective 5: validate NSGA-II results against
existing infrastructure, a repeated random baseline, and a greedy
density-only (coverage-maximising, equity-blind) baseline, plus a
hypervolume indicator and a sensitivity analysis on core parameters
(service radius, station budget, suitability pre-filter threshold).

Still running on SYNTHETIC placeholder siting layers -- see
synthetic_data.py. The validation *methodology* here is real and
reusable unchanged once real data replaces the layers.
"""

import sys
import json
import copy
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
from nsga2 import NSGA2, run_robust

OUT_DIR = "outputs"


def run_nsga2(problem, pop_size=None, n_generations=None, seed=42):
    pop_size = pop_size or siting_problem.NSGA_POP_SIZE
    n_generations = n_generations or siting_problem.NSGA_GENERATIONS
    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    optimizer = NSGA2(n_genes=len(problem["elig_idx"]), evaluate_fn=evaluate_fn,
                       repair_fn=repair_fn, pop_size=pop_size, seed=seed, init_fn=init_fn)
    result = optimizer.run(n_generations=n_generations, verbose=False)
    pareto_obj = result["pareto_objectives"]
    coverage_pct = -pareto_obj[:, 0] * 100
    gini_vals = pareto_obj[:, 1]
    order = np.argsort(coverage_pct)
    return coverage_pct[order], gini_vals[order], repair_fn


def build_base_problem(ctx):
    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    weight_samples, mean_w, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    mean_suit, _, _, _ = fuzzy_ahp.suitability_surface(layers["criterion_layers"], weight_samples)
    demand = ctx.demand()
    problem = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
    return xs, ys, layers, mean_suit, demand, problem


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Phase 5: baselines, hypervolume and sensitivity analysis")
    run_setup.add_arguments(ap)
    args = ap.parse_args()
    print("=" * 70)
    print("PHASE 5: VALIDATION -- baselines, hypervolume, sensitivity analysis")
    print("=" * 70)
    ctx = run_setup.prepare(args)
    OUT_DIR, label = ctx.out_dir, ctx.label
    stations_kind = "compiled inventory, candidate records" if ctx.use_real else "synthetic"
    print(f"*** {label.upper()} ***")

    xs, ys, layers, mean_suit, demand, problem = build_base_problem(ctx)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    print("\n[2/3] Baselines (computed first: the greedy solution seeds NSGA-II below)...")
    ex_x, ex_y = layers["existing_stations_xy"]
    ex_cov, ex_gini = val.coverage_and_gini_for_points(
        ex_x, ex_y, xs, ys, demand, problem["zone_id"], problem["n_zones"])
    print(f"    existing infrastructure ({stations_kind}):  coverage={ex_cov:.1f}%  gini={ex_gini:.3f}")

    rand_cov, rand_gini = val.random_baseline(problem, repair_fn, n_repeats=50)
    print(f"    random baseline, {siting_problem.K_MIN}-{siting_problem.K_MAX} stations (50 repeats): "
          f"coverage={rand_cov.mean():.1f}% (sd {rand_cov.std():.1f})  "
          f"gini={rand_gini.mean():.3f} (sd {rand_gini.std():.3f})")
    randk_cov, randk_gini = val.random_baseline(problem, repair_fn, n_repeats=50,
                                                 n_stations=siting_problem.K_MAX)
    print(f"    random baseline, fixed {siting_problem.K_MAX} stations (50 repeats): "
          f"coverage={randk_cov.mean():.1f}% (sd {randk_cov.std():.1f})  "
          f"gini={randk_gini.mean():.3f} (sd {randk_gini.std():.3f})")

    seeds = val.coverage_seeds(problem)
    greedy, exact = seeds["greedy"], seeds["exact"]
    if exact is not None:
        print(f"    exact coverage optimum (ILP, n={exact['n_selected']}):  "
              f"coverage={exact['coverage_pct']:.1f}%  gini={exact['gini']:.3f}"
              f"{'' if exact['proven_optimal'] else '  (not proven optimal)'}")
    print(f"    greedy density-only (n={greedy['n_selected']}):        "
          f"coverage={greedy['coverage_pct']:.1f}%  gini={greedy['gini']:.3f}")

    print("\n[1/3] Running NSGA-II -- two runs merged (one seeded with the greedy "
          "solution above), per the convergence fix documented in nsga2.run_robust...")
    result = run_robust(len(problem["elig_idx"]), evaluate_fn, repair_fn,
                         heuristic_individual=seeds["individuals"],
                         pop_size=siting_problem.NSGA_POP_SIZE,
                         n_generations=siting_problem.NSGA_GENERATIONS, init_fn=init_fn)
    pareto_obj = result["pareto_objectives"]
    coverage_pct = -pareto_obj[:, 0] * 100
    gini_vals = pareto_obj[:, 1]
    order = np.argsort(coverage_pct)
    coverage_pct, gini_vals = coverage_pct[order], gini_vals[order]
    print(f"    Pareto front: {len(coverage_pct)} solutions, "
          f"coverage {coverage_pct.min():.1f}-{coverage_pct.max():.1f}%, "
          f"gini {gini_vals.min():.3f}-{gini_vals.max():.3f}")
    single_cov, single_gini, _ = run_nsga2(problem, seed=42)
    hv_single = val.hypervolume_2d(single_cov, single_gini)
    print(f"    (for comparison, one unseeded run with the same budget: best coverage {single_cov.max():.1f}% "
          f"vs the greedy baseline's {greedy['coverage_pct']:.1f}%)")

    hv_nsga2 = val.hypervolume_2d(coverage_pct, gini_vals)
    rand_nd_cov, rand_nd_gini = val.non_dominated_subset(rand_cov, rand_gini)
    hv_random = val.hypervolume_2d(rand_nd_cov, rand_nd_gini)
    print(f"\n    hypervolume (ref: 0% coverage, gini=1):")
    print(f"      NSGA-II Pareto front:            {hv_nsga2:.2f}")
    randk_nd_cov, randk_nd_gini = val.non_dominated_subset(randk_cov, randk_gini)
    hv_random_k = val.hypervolume_2d(randk_nd_cov, randk_nd_gini)
    for label, hv_r, nd, allpts in (
            (f"random, {siting_problem.K_MIN}-{siting_problem.K_MAX} stations", hv_random, rand_nd_cov, rand_cov),
            (f"random, fixed {siting_problem.K_MAX} stations", hv_random_k, randk_nd_cov, randk_cov)):
        print(f"      {label} (non-dom subset): {hv_r:.2f}  "
              f"({len(nd)}/{len(allpts)} random points were non-dominated)")
        print(f"        NSGA-II improvement over it: {(hv_nsga2 / hv_r - 1) * 100:+.1f}%"
              if hv_r > 0 else "        (this baseline's hypervolume is 0)")

    def dominates_point(front_cov, front_gini, pt_cov, pt_gini):
        return np.any((front_cov >= pt_cov) & (front_gini <= pt_gini) &
                       ((front_cov > pt_cov) | (front_gini < pt_gini)))

    print(f"\n    Is greedy density-only dominated by the NSGA-II front? "
          f"{dominates_point(coverage_pct, gini_vals, greedy['coverage_pct'], greedy['gini'])}")
    print(f"    Is existing infrastructure dominated by the NSGA-II front? "
          f"{dominates_point(coverage_pct, gini_vals, ex_cov, ex_gini)}")

    # --- baseline comparison plot ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(rand_cov, rand_gini, s=14, color="lightgray", alpha=0.8,
               label=f"random baseline, {siting_problem.K_MIN}-{siting_problem.K_MAX} stations (50 runs)")
    ax.scatter(randk_cov, randk_gini, s=14, color="#E0A458", alpha=0.8, marker="v",
               label=f"random baseline, fixed {siting_problem.K_MAX} stations (50 runs)")
    ax.plot(coverage_pct, gini_vals, "o-", color="#2A6F97", markersize=5, label="NSGA-II Pareto front")
    ax.scatter([greedy["coverage_pct"]], [greedy["gini"]], s=90, color="#BB4430", marker="s",
               edgecolor="black", label="greedy density-only (equity-blind)", zorder=5)
    ax.scatter([ex_cov], [ex_gini], s=90, color="#548C2F", marker="D",
               edgecolor="black", label=f"existing infrastructure ({stations_kind})", zorder=5)
    ax.set_xlabel("Demand coverage (%)")
    ax.set_ylabel("Gini coefficient (equity; lower = better)")
    ax.set_title(f"NSGA-II Pareto front vs. baselines\n({label})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/validation_baselines.png", dpi=140)
    plt.close(fig)

    # --- [3/3] sensitivity analysis ---
    print("\n[3/3] Sensitivity analysis...")
    sensitivity_results = []
    base_radius = siting_problem.SERVICE_RADIUS_M
    base_kmin, base_kmax = siting_problem.K_MIN, siting_problem.K_MAX
    base_floor = siting_problem.SUITABILITY_PERCENTILE_FLOOR

    def compromise(problem_local):
        """Same optimiser settings as the main run above (run_robust,
        greedy-seeded, pop=60/gen=60). Returns the middle solution of the
        front plus whole-front measures, which are steadier than one point."""
        def ev(ind):
            return siting_problem.evaluate(ind, problem_local)

        def rep(ind, rng):
            return siting_problem.repair(ind, rng, problem_local)

        def init(rng):
            return siting_problem.random_individual(rng, problem_local)

        s_local = val.coverage_seeds(problem_local)
        res = run_robust(len(problem_local["elig_idx"]), ev, rep, heuristic_individual=s_local["individuals"],
                         pop_size=siting_problem.NSGA_POP_SIZE,
                         n_generations=siting_problem.NSGA_GENERATIONS, init_fn=init)
        cov = -res["pareto_objectives"][:, 0] * 100
        gin = res["pareto_objectives"][:, 1]
        order = np.argsort(cov)
        cov, gin = cov[order], gin[order]
        mid = len(cov) // 2
        best = res["pareto_individuals"][int(np.argmin(res["pareto_objectives"][:, 0]))]
        extra = dict(coverage_max=float(cov.max()), gini_min=float(gin.min()),
                     hypervolume=float(val.hypervolume_2d(cov, gin)),
                     max_coverage_sites=[int(i) for i in problem_local["elig_idx"][np.where(best == 1)[0]]],
                     compromise_sites=[int(i) for i in problem_local["elig_idx"][
                         np.where(res["pareto_individuals"][int(order[mid])] == 1)[0]]])
        return float(cov[mid]), float(gin[mid]), len(cov), extra

    print("    (each sweep point uses run_robust with the main run's settings)")
    for radius in (400, 500, 600, 1000, 2000):
        siting_problem.SERVICE_RADIUS_M = radius
        problem_r = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
        c, g, npf, extra = compromise(problem_r)
        sensitivity_results.append(dict(param="service_radius_m", value=radius, coverage_pct=c, gini=g, pareto_size=npf, **extra))
        print(f"    service_radius={radius}m  -> compromise coverage={c:.1f}%  gini={g:.3f}")
    siting_problem.SERVICE_RADIUS_M = base_radius

    for kmax in (30, 40, 50):
        siting_problem.K_MIN, siting_problem.K_MAX = base_kmin, kmax
        problem_k = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
        c, g, npf, extra = compromise(problem_k)
        sensitivity_results.append(dict(param="k_max_budget", value=kmax, coverage_pct=c, gini=g, pareto_size=npf, **extra))
        print(f"    k_max={kmax} stations  -> compromise coverage={c:.1f}%  gini={g:.3f}")
    siting_problem.K_MIN, siting_problem.K_MAX = base_kmin, base_kmax

    for floor in (20, 40, 60):
        siting_problem.SUITABILITY_PERCENTILE_FLOOR = floor
        problem_f = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
        c, g, npf, extra = compromise(problem_f)
        sensitivity_results.append(dict(param="suitability_floor_pct", value=floor, coverage_pct=c, gini=g,
                                         pareto_size=npf, n_eligible=len(problem_f["elig_idx"]), **extra))
        print(f"    suitability_floor={floor}th pct  -> compromise coverage={c:.1f}%  gini={g:.3f}  "
              f"(n_eligible={len(problem_f['elig_idx'])})")
    siting_problem.SUITABILITY_PERCENTILE_FLOOR = base_floor

    # grid-proximity proxy: the straight-line distance to a substation within
    # which a site counts as connectable. It decides which zones can get a
    # station at all, and so sets a floor under the Gini.
    base_proxy = siting_problem.GRID_PROXIMITY_PROXY_M
    for proxy in (1000.0, 2500.0, 5000.0):
        siting_problem.GRID_PROXIMITY_PROXY_M = proxy
        problem_p = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
        zone_p = problem_p["zone_id"]
        zdemand = np.bincount(zone_p[zone_p >= 0], weights=demand[zone_p >= 0], minlength=problem_p["n_zones"])
        zelig = zone_p[problem_p["elig_idx"]]
        zelig = np.bincount(zelig[zelig >= 0], minlength=problem_p["n_zones"])
        unservable = int(((zdemand > 0) & (zelig == 0)).sum())
        c, g, npf, extra = compromise(problem_p)
        sensitivity_results.append(dict(param="grid_proximity_proxy_m", value=proxy, coverage_pct=c, gini=g,
                                         pareto_size=npf, n_eligible=len(problem_p["elig_idx"]),
                                         zones_with_demand=int((zdemand > 0).sum()),
                                         zones_without_eligible_site=unservable, **extra))
        print(f"    grid-proximity proxy={proxy / 1000:g} km  -> {len(problem_p['elig_idx'])} eligible sites, "
              f"{unservable} zones with no eligible site, coverage up to {extra['coverage_max']:.1f}%, "
              f"lowest Gini on the front {extra['gini_min']:.3f}")
    siting_problem.GRID_PROXIMITY_PROXY_M = base_proxy

    # demand split: the 0.7 population / 0.3 POI weighting is an assumption
    # (docs/decisions.md), so check how much the answer depends on it.
    # Coverage percentages are not comparable across splits, because each
    # split defines demand differently. Two comparable measures are added
    # for the highest-coverage solution of each split: how many of its
    # sites it shares with the base case's, and how much BASE-CASE demand
    # it covers.
    pop_n, poi_n = ctx.pop_n, ctx.poi_n
    base_w = siting_problem.DEMAND_WEIGHT_POPULATION
    split_rows = {}
    for w_pop in (base_w, 0.5, 1.0):
        demand_w = w_pop * pop_n + (1 - w_pop) * poi_n
        problem_d = siting_problem.build_problem(xs, ys, demand_w, mean_suit, layers["grid_dist_m"])
        c, g, npf, extra = compromise(problem_d)
        split_rows[w_pop] = dict(param="demand_weight_population", value=w_pop, coverage_pct=c, gini=g,
                                 pareto_size=npf, **extra)
    # how many stations each case shares with the base-case compromise layout
    base_compromise = set(split_rows[base_w]["compromise_sites"])
    for row in list(sensitivity_results) + list(split_rows.values()):
        if "compromise_sites" in row:
            row["sites_shared_with_base_compromise"] = int(len(base_compromise & set(row["compromise_sites"])))
            row["compromise_n_stations"] = int(len(row["compromise_sites"]))
    print("    stations shared with the base compromise layout: " + ", ".join(
        f"{r['param']}={r['value']:g}: {r['sites_shared_with_base_compromise']}/{r['compromise_n_stations']}"
        for r in list(sensitivity_results) + [split_rows[k] for k in sorted(split_rows)]
        if "sites_shared_with_base_compromise" in r))
    base_sites = set(split_rows[base_w]["max_coverage_sites"])
    for w_pop in sorted(split_rows):
        row = split_rows[w_pop]
        sites = np.array(row["max_coverage_sites"])
        row["site_overlap_with_base_jaccard"] = float(len(base_sites & set(sites.tolist())) /
                                                      len(base_sites | set(sites.tolist())))
        row["base_demand_coverage_of_max_coverage_solution_pct"] = float(val.coverage_and_gini_for_points(
            xs[sites], ys[sites], xs, ys, demand, problem["zone_id"], problem["n_zones"])[0])
        sensitivity_results.append(row)
        print(f"    demand split {w_pop:.1f} pop / {1 - w_pop:.1f} POI  -> highest-coverage solution covers "
              f"{row['base_demand_coverage_of_max_coverage_solution_pct']:.1f}% of base-case demand, "
              f"shares {row['site_overlap_with_base_jaccard']:.0%} of sites with the base case (Jaccard)")

    # --- sensitivity plot ---
    params = sorted(set(r["param"] for r in sensitivity_results))
    fig, axes = plt.subplots(1, len(params), figsize=(5 * len(params), 4.5))
    for ax, p in zip(axes, params):
        rows = [r for r in sensitivity_results if r["param"] == p]
        xvals = [r["value"] for r in rows]
        cov = [r["coverage_pct"] for r in rows]
        gin = [r["gini"] for r in rows]
        ax2 = ax.twinx()
        l1, = ax.plot(xvals, cov, "o-", color="#2A6F97", label="coverage %")
        l2, = ax2.plot(xvals, gin, "s--", color="#BB4430", label="gini")
        ax.set_xlabel(p)
        ax.set_ylabel("coverage %", color="#2A6F97")
        ax2.set_ylabel("gini", color="#BB4430")
        ax.set_title(p)
        ax.grid(alpha=0.3)
    fig.suptitle("Sensitivity analysis: compromise-solution response to core parameters\n"
                 f"({label})")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/sensitivity_analysis.png", dpi=140)
    plt.close(fig)

    summary = dict(
        note=ctx.note,
        data_type=ctx.data_type,
        equity_zones=ctx.run_record["equity_zones"],
        optimiser_budget=ctx.run_record["optimiser_budget"],
        demand_weighting=siting_problem.demand_weighting_record(),
        grid_cell_size_m=float(siting_problem.GRID_CELL_SIZE_M),
        nsga2_pareto_front_size=len(coverage_pct),
        existing_infrastructure=dict(coverage_pct=float(ex_cov), gini=float(ex_gini)),
        random_baseline=dict(mean_coverage_pct=float(rand_cov.mean()), std_coverage_pct=float(rand_cov.std()),
                              mean_gini=float(rand_gini.mean()), std_gini=float(rand_gini.std()), n_repeats=50,
                              n_stations=f"{siting_problem.K_MIN}-{siting_problem.K_MAX}"),
        random_baseline_fixed_k=dict(mean_coverage_pct=float(randk_cov.mean()), std_coverage_pct=float(randk_cov.std()),
                                      mean_gini=float(randk_gini.mean()), std_gini=float(randk_gini.std()),
                                      n_repeats=50, n_stations=int(siting_problem.K_MAX)),
        exact_coverage_optimum=(dict(coverage_pct=float(exact["coverage_pct"]), gini=float(exact["gini"]),
                                     n_selected=int(exact["n_selected"]),
                                     proven_optimal=exact["proven_optimal"]) if exact else None),
        optimiser=dict(method="run_robust", pop_size=siting_problem.NSGA_POP_SIZE,
                       n_generations=siting_problem.NSGA_GENERATIONS,
                       seeded_with=["greedy max-coverage"] + (["exact coverage optimum (ILP)"] if exact else [])),
        greedy_density_only=dict(coverage_pct=float(greedy["coverage_pct"]), gini=float(greedy["gini"]),
                                   n_selected=int(greedy["n_selected"])),
        hypervolume=dict(nsga2=float(hv_nsga2), random_non_dominated=float(hv_random),
                          random_non_dominated_count=int(len(rand_nd_cov)),
                          random_fixed_k_non_dominated=float(hv_random_k),
                          random_fixed_k_non_dominated_count=int(len(randk_nd_cov)),
                          nsga2_improvement_pct_over_random=float((hv_nsga2 / hv_random - 1) * 100) if hv_random > 0 else None,
                          nsga2_improvement_pct_over_random_fixed_k=float((hv_nsga2 / hv_random_k - 1) * 100) if hv_random_k > 0 else None),
        single_unseeded_run=dict(coverage_max_pct=float(single_cov.max()), gini_min=float(single_gini.min()),
                                  pareto_front_size=int(len(single_cov)), hypervolume=float(hv_single)),
        dominance=dict(
            greedy_dominated_by_nsga2=bool(dominates_point(coverage_pct, gini_vals, greedy["coverage_pct"], greedy["gini"])),
            existing_infra_dominated_by_nsga2=bool(dominates_point(coverage_pct, gini_vals, ex_cov, ex_gini)),
        ),
        sensitivity_analysis=sensitivity_results,
    )
    with open(f"{OUT_DIR}/phase5_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote outputs to {OUT_DIR}/: validation_baselines.png, sensitivity_analysis.png, phase5_summary.json")


if __name__ == "__main__":
    main()

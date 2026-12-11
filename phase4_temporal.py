"""
phase4_temporal.py
-------------------
Thesis Objective 4: project spatially distributed demand to 2030 and
2035 using the Bass diffusion model, and assess how optimal placements
shift across planning horizons.

Two things happen here that are worth flagging explicitly:

1. Bass diffusion (src/bass_diffusion.py) gives a TOTAL adoption growth
   factor over time -- it says nothing about WHERE new adopters will be.
   Naively multiplying every cell's demand by the same growth factor
   would leave the coverage *fraction* objective unchanged (scaling
   demand uniformly cancels out of a ratio), so NSGA-II would pick
   identical placements at every horizon -- defeating the point of this
   phase. That's not a real property of technology diffusion anyway:
   the geography-of-innovation literature (Hägerstrand's spatial
   diffusion model is the classic reference) consistently finds early
   adoption clusters in urban cores before spreading outward, i.e. the
   *spatial pattern* of demand flattens toward the periphery over time,
   not just its magnitude.

2. So a `periphery_diffusion` blend is applied here as an EXPLICIT,
   documented modelling assumption (not something derived from Nepal-
   specific data, which doesn't exist for this): each horizon's spatial
   demand pattern is blended between today's pattern and a spatially
   uniform one, by a factor that increases with time-from-now, before
   being rescaled so the *total* matches the Bass-projected growth
   factor. Treat the exact blend weights as a modelling choice to
   sensitivity-test in the real thesis, not an empirical finding.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import argparse
import run_setup
import fuzzy_ahp
import siting_problem
import bass_diffusion as bd
import validation as val
from nsga2 import run_robust

OUT_DIR = "outputs"
HORIZONS = [
    dict(year=2024, label="2024 (baseline)", periphery_blend=0.0),
    dict(year=2030, label="2030", periphery_blend=0.30),
    dict(year=2035, label="2035", periphery_blend=0.50),
]


def periphery_diffused_demand(base_demand, xs, ys, blend, total_scale):
    """
    Blend base_demand's spatial pattern toward a spatially-uniform
    pattern by `blend` (0 = unchanged pattern, 1 = fully uniform), then
    rescale so the new total equals total_scale * base_demand.sum().
    """
    uniform = np.full_like(base_demand, base_demand.mean())
    blended_shape = (1 - blend) * base_demand + blend * uniform
    blended_shape = blended_shape / blended_shape.sum()  # normalise to a share
    target_total = base_demand.sum() * total_scale
    return blended_shape * target_total


def run_one_horizon(xs, ys, bbox_utm, layers, mean_suit, base_demand,
                     grid_dist_m, growth_params, horizon):
    total_scale = bd.growth_factor(growth_params, 2024, horizon["year"]) if horizon["year"] != 2024 else 1.0
    demand = periphery_diffused_demand(base_demand, xs, ys, horizon["periphery_blend"], total_scale)

    problem = siting_problem.build_problem(xs, ys, demand, mean_suit, grid_dist_m)

    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    # same optimiser set-up as run_pipeline.py: an unseeded run and a
    # greedy-seeded run merged (a single unseeded run reaches only about
    # 90% of the greedy baseline's coverage on this problem size)
    seeds = val.coverage_seeds(problem)
    result = run_robust(len(problem["elig_idx"]), evaluate_fn, repair_fn,
                        heuristic_individual=seeds["individuals"],
                        pop_size=siting_problem.NSGA_POP_SIZE,
                        n_generations=siting_problem.NSGA_GENERATIONS, init_fn=init_fn)

    pareto_obj = result["pareto_objectives"]
    coverage_pct = -pareto_obj[:, 0] * 100
    gini_vals = pareto_obj[:, 1]
    order = np.argsort(coverage_pct)
    coverage_pct, gini_vals = coverage_pct[order], gini_vals[order]
    individuals = [result["pareto_individuals"][i] for i in order]
    mid = len(individuals) // 2
    chosen_sites = problem["elig_idx"][np.where(individuals[mid] == 1)[0]]

    return dict(
        year=horizon["year"], label=horizon["label"],
        total_scale=total_scale, demand_total=float(demand.sum()),
        coverage_pct=coverage_pct, gini=gini_vals,
        compromise_coverage=float(coverage_pct[mid]), compromise_gini=float(gini_vals[mid]),
        front_size=int(len(coverage_pct)), coverage_max=float(coverage_pct.max()),
        gini_min=float(gini_vals.min()), hypervolume=float(val.hypervolume_2d(coverage_pct, gini_vals)),
        compromise_sites_xy=(xs[chosen_sites], ys[chosen_sites]),
        n_stations=int(len(chosen_sites)),
        problem=problem, layouts=dict(highest_coverage=individuals[-1], compromise=individuals[mid]),
    )


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Phase 4: demand projection to 2030/2035 and placements by horizon")
    run_setup.add_arguments(ap)
    args = ap.parse_args()
    print("=" * 70)
    print("PHASE 4: TEMPORAL DEMAND PROJECTION (Bass diffusion) -- 2024/2030/2035")
    print("=" * 70)
    ctx = run_setup.prepare(args)
    OUT_DIR = ctx.out_dir
    # the spatial shift of future demand is an assumption on either kind of data
    label = f"{ctx.label}; future demand pattern: ASSUMED periphery blend"
    print(f"*** {label.upper()} ***")

    lit_params = bd.literature_prior()
    direct_params = bd.fit_direct()
    print(f"\nBass fit (literature-prior, primary):  p={lit_params['p']}, q={lit_params['q']}, "
          f"m={lit_params['m']:.0f}, R2={lit_params['r2']:.3f}")
    print(f"Bass fit (direct, for comparison):     p={direct_params['p']:.4f}, q={direct_params['q']:.4f}, "
          f"m={direct_params['m']:.0f}, R2={direct_params['r2']:.3f}")
    growth_ranges = {}
    fw = bd.four_wheeler_projection()
    prim = fw["by_literature_p"][str(bd.LITERATURE_P_PRIMARY)]
    print(f"  scope: four-wheeled EVs. One sourced stock figure ({fw['stock_figure']['four_wheelers_total']:,} in "
          f"{fw['stock_figure']['year']}, ISET-Nepal 2024 citing DoTM) scales the literature-prior curve; "
          f"projected stock with p=0.02: " + ", ".join(f"{y}: {v:,.0f}" for y, v in prim["projected_stock"].items()))
    print("  (the growth factors below do not depend on that scale, so they equal the all-EV ones)")
    for y in (2030, 2035):
        gr = bd.growth_factor_range(2024, y)
        growth_ranges[str(y)] = gr
        print(f"  growth factor 2024->{y}:  primary {gr['primary']:.2f}x  "
              f"(range {gr['low']:.2f}x to {gr['high']:.2f}x over literature p values)   "
              f"direct fit, comparison only: {gr['direct_fit_comparison']:.2f}x")

    # --- Bass projection plot ---
    years_plot = np.linspace(2022, 2036, 100)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    lit_curves = np.array([bd.project(f, years_plot) for f in bd.literature_prior_range()])
    ax.fill_between(years_plot, lit_curves.min(axis=0), lit_curves.max(axis=0), color="#2A6F97", alpha=0.2,
                    label="literature-prior range (p = 0.01 to 0.025)")
    ax.plot(years_plot, bd.project(lit_params, years_plot), label="literature-prior, primary (p=0.02, q=0.4)", color="#2A6F97")
    ax.plot(years_plot, bd.project(direct_params, years_plot), label="direct fit (comparison only)", color="#BB4430", linestyle="--")
    real_years = [d[0] for d in bd.NEPAL_EV_CUMULATIVE]
    real_vals = [d[1] for d in bd.NEPAL_EV_CUMULATIVE]
    confs = [d[2] for d in bd.NEPAL_EV_CUMULATIVE]
    colors = {"sourced": "black", "reconciled": "gray", "estimate": "lightgray"}
    for yr, v, c in zip(real_years, real_vals, confs):
        ax.scatter([yr], [v], color=colors[c], edgecolor="black", zorder=5, s=50)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative EV registrations, Nepal")
    ax.set_title("Bass diffusion fit vs. reconciled real registration data\n"
                  "(dot shade: black=sourced, gray=reconciled, light=estimate)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/bass_diffusion_fit.png", dpi=140)
    plt.close(fig)

    # --- siting layers ---
    xs, ys, layers, bbox_utm = ctx.xs, ctx.ys, ctx.layers, None
    weight_samples, mean_w, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    mean_suit, _, _, _ = fuzzy_ahp.suitability_surface(layers["criterion_layers"], weight_samples)
    base_demand = ctx.demand()

    print("\nRunning NSGA-II for each horizon (this uses the literature-prior growth factors)...")
    results = []
    for horizon in HORIZONS:
        r = run_one_horizon(xs, ys, bbox_utm, layers, mean_suit, base_demand,
                             layers["grid_dist_m"], lit_params, horizon)
        results.append(r)
        print(f"  {r['label']:16s}  demand_total_scale={r['total_scale']:.2f}x  "
              f"compromise coverage={r['compromise_coverage']:.1f}%  "
              f"gini={r['compromise_gini']:.3f}  n_stations={r['n_stations']}")

    # What happens if the stations chosen for 2024 are simply left where they
    # are? The 2024 layouts are scored, unchanged, on each later year's
    # demand, next to the layouts re-optimised for that year.
    fixed_layouts = []
    base = results[0]
    print("\n2024 layouts kept fixed, scored on later demand (re-optimised for that year in brackets):")
    for r in results:
        row = {"label": r["label"]}
        for name, ind in base["layouts"].items():
            obj = siting_problem.evaluate(ind, r["problem"])
            row[name] = {"coverage_pct": float(-obj[0] * 100), "gini": float(obj[1])}
        row["reoptimised"] = {"highest_coverage": {"coverage_pct": r["coverage_max"]},
                              "compromise": {"coverage_pct": r["compromise_coverage"], "gini": r["compromise_gini"]}}
        fixed_layouts.append(row)
        print(f"  {r['label']:16s}  highest-coverage layout: {row['highest_coverage']['coverage_pct']:.1f}% "
              f"[{r['coverage_max']:.1f}%]   compromise layout: {row['compromise']['coverage_pct']:.1f}%, "
              f"Gini {row['compromise']['gini']:.3f} [{r['compromise_coverage']:.1f}%, {r['compromise_gini']:.3f}]")

    # --- comparison plot: Pareto fronts across horizons ---
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors3 = ["#2A6F97", "#BB4430", "#548C2F"]
    for r, c in zip(results, colors3):
        ax.plot(r["coverage_pct"], r["gini"], "o-", color=c, label=r["label"], markersize=4)
    ax.set_xlabel("Demand coverage (%)")
    ax.set_ylabel("Gini coefficient (equity)")
    ax.set_title(f"Pareto fronts across planning horizons\n({label})", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/pareto_fronts_by_horizon.png", dpi=140)
    plt.close(fig)

    # --- comparison plot: how compromise placements shift ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True)
    for ax, r, c in zip(axes, results, colors3):
        ax.scatter(xs, ys, c=mean_suit, cmap="YlGn", s=4, alpha=0.4)
        sx, sy = r["compromise_sites_xy"]
        ax.scatter(sx, sy, c=c, s=35, marker="^", edgecolor="black", linewidth=0.4)
        ax.set_title(f"{r['label']}\n{r['compromise_coverage']:.1f}% cov, gini={r['compromise_gini']:.3f}, "
                     f"n={r['n_stations']}")
        ax.set_xlabel("UTM easting (m)")
    axes[0].set_ylabel("UTM northing (m)")
    fig.suptitle(f"Compromise Pareto solution, by horizon ({label})")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/placements_by_horizon.png", dpi=140)
    plt.close(fig)

    summary = {
        "note": ("Not a finding. Siting layers: " + ctx.data_type + ". Bass input: real but reconciled from "
                 "secondary sources. The spatial pattern of future demand comes from an ASSUMED periphery blend, "
                 "which alone produces the change in coverage across horizons."),
        "periphery_blend_by_horizon": {h["label"]: h["periphery_blend"] for h in HORIZONS},
        "optimiser_budget": ctx.run_record["optimiser_budget"],
        "equity_zones": ctx.run_record["equity_zones"],
        "data_type": {"siting_layers": ctx.data_type,
                      "future_demand_pattern": "ASSUMED periphery blend (not estimated from data)",
                      "bass_input": "REAL, reconciled from secondary sources (partly back-calculated / estimated)"},
        "demand_weighting": siting_problem.demand_weighting_record(),
        "grid_cell_size_m": float(siting_problem.GRID_CELL_SIZE_M),
        "bass_primary_method": "literature prior (p, q from Becker et al. 2009 via Massiani & Gohs 2015; only m fitted)",
        "growth_factor_from_2024": growth_ranges,
        "vehicle_scope": ("four-wheeled EVs (cars, taxis, jeeps/vans, microbuses, buses); two- and three-wheelers "
                          "are out of scope"),
        "growth_factor_note": ("The primary growth factors come from the literature-prior Bass curve. With p and q "
                               "fixed they do not depend on the market potential m, so they are the same for "
                               "four-wheelers as for all EVs; only the start year T0 and the literature range of p "
                               "matter. The direct fit shown for comparison is on the ALL-EV series."),
        "four_wheeler_projection": bd.four_wheeler_projection(),
        "bass_literature_prior": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                    for k, v in lit_params.items()},
        "bass_direct_fit": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                              for k, v in direct_params.items()},
        "fixed_2024_layouts_on_later_demand": fixed_layouts,
        "horizons": [
            {"label": r["label"], "demand_scale": r["total_scale"],
             "compromise_coverage_pct": r["compromise_coverage"],
             "compromise_gini": r["compromise_gini"], "n_stations": r["n_stations"],
             "front_size": r["front_size"], "coverage_max_pct": r["coverage_max"],
             "gini_min": r["gini_min"], "hypervolume": r["hypervolume"]}
            for r in results
        ],
    }
    with open(f"{OUT_DIR}/phase4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote outputs to {OUT_DIR}/: bass_diffusion_fit.png, pareto_fronts_by_horizon.png, "
          f"placements_by_horizon.png, phase4_summary.json")


if __name__ == "__main__":
    main()

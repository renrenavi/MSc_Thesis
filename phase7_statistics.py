"""
phase7_statistics.py
--------------------
How much better is NSGA-II than the baselines, and how sure are we?
(roadmap item 3.2, first part)

Every method places EXACTLY the same number of stations (K_MAX), so that
no method looks better merely by using more stations. The comparison is
repeated over N_SEEDS independent random seeds.

Methods
  nsga2          run_robust(): one unseeded NSGA-II run plus one seeded with
                 the greedy solution and the exact coverage optimum, merged.
  nsga2_unseeded the same two NSGA-II runs merged, but neither is given the
                 greedy solution or the exact optimum. This shows how much of
                 nsga2's advantage comes from the search itself and how much
                 from the two solutions handed to it.
  random_search  the same number of solution evaluations as nsga2, spent on
                 random feasible solutions; its non-dominated subset is its
                 "front". This is the fair random baseline: same stations,
                 same evaluation budget, no search.
  greedy         the greedy max-coverage solution (one point, no seed).
  exact          the integer-programme coverage optimum (one point, no seed).

Metric
  Hypervolume of a front in the (coverage %, Gini) plane, relative to the
  reference point (coverage 0 %, Gini 1): the area of the plane that the
  front dominates. Larger is better; the largest possible value is 100.
  Coverage is the share of total demand within the service radius; the
  Gini is over the zones' demand-coverage rates.

Reported
  mean, standard deviation and 95 % confidence interval (Student's t) of
  each method's hypervolume, best coverage and best Gini over the seeds;
  the improvement of nsga2 over random_search,

      improvement % = 100 * (mean HV of nsga2 - mean HV of random_search)
                            / mean HV of random_search,

  with a bootstrap 95 % interval; and a Wilcoxon signed-rank test on the
  per-seed differences (seed i of nsga2 against seed i of random_search).

Outputs: statistics_runs.csv, statistics_summary.json, statistics.png in
the run's output folder. On real data these are still "REAL data,
PLACEHOLDER AHP weights", not findings.
"""

import argparse
import csv
import json
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "src")
import fuzzy_ahp
import run_setup
import siting_problem
import validation as val
from nsga2 import run_robust

N_SEEDS_DEFAULT = 30


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                ci95_low=float(v.mean() - half), ci95_high=float(v.mean() + half),
                min=float(v.min()), max=float(v.max()), n=int(len(v)))


def main():
    ap = argparse.ArgumentParser(description="Phase 7: multi-seed comparison with matched station budgets")
    run_setup.add_arguments(ap)
    ap.add_argument("--seeds", type=int, default=N_SEEDS_DEFAULT, help="number of independent seeds")
    args = ap.parse_args()
    t0 = time.time()
    print("=" * 70)
    print("PHASE 7: MULTI-SEED COMPARISON, MATCHED STATION BUDGETS")
    print("=" * 70)
    ctx = run_setup.prepare(args)
    out_dir, label = ctx.out_dir, ctx.label
    print(f"*** {label.upper()} ***")

    k = siting_problem.K_MAX
    siting_problem.K_MIN = k                      # every solution of every method has exactly k stations
    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    weight_samples, _, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    mean_suit, _, _, _ = fuzzy_ahp.suitability_surface(layers["criterion_layers"], weight_samples)
    problem = siting_problem.build_problem(xs, ys, ctx.demand(), mean_suit, layers["grid_dist_m"])
    n_elig = len(problem["elig_idx"])

    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    seeds_ref = val.coverage_seeds(problem)
    greedy, exact = seeds_ref["greedy"], seeds_ref["exact"]
    pop, gens = siting_problem.NSGA_POP_SIZE, siting_problem.NSGA_GENERATIONS
    n_evaluations = 2 * pop * (gens + 1)          # two runs, each: initial population + one batch per generation
    print(f"\n{n_elig} eligible sites; exactly {k} stations per solution; {args.seeds} seeds; "
          f"{gens} generations; {n_evaluations} evaluations per method and seed")
    print(f"greedy: {greedy['coverage_pct']:.2f}% (Gini {greedy['gini']:.3f}); "
          + (f"exact coverage optimum: {exact['coverage_pct']:.2f}% (Gini {exact['gini']:.3f}, "
             f"{'proven' if exact['proven_optimal'] else 'not proven'})" if exact else "no exact solution"))

    rows = []
    for s in range(args.seeds):
        ts = time.time()
        res = run_robust(n_elig, evaluate_fn, repair_fn, heuristic_individual=seeds_ref["individuals"],
                         pop_size=pop, n_generations=gens, seed=1000 + s, init_fn=init_fn)
        cov = -res["pareto_objectives"][:, 0] * 100
        gin = res["pareto_objectives"][:, 1]
        rows.append(dict(method="nsga2", seed=s, hypervolume=val.hypervolume_2d(cov, gin),
                         best_coverage_pct=cov.max(), best_gini=gin.min(), front_size=len(cov)))

        res_u = run_robust(n_elig, evaluate_fn, repair_fn, heuristic_individual=None,
                           pop_size=pop, n_generations=gens, seed=1000 + s, init_fn=init_fn)
        cov_u = -res_u["pareto_objectives"][:, 0] * 100
        gin_u = res_u["pareto_objectives"][:, 1]
        rows.append(dict(method="nsga2_unseeded", seed=s, hypervolume=val.hypervolume_2d(cov_u, gin_u),
                         best_coverage_pct=cov_u.max(), best_gini=gin_u.min(), front_size=len(cov_u)))

        rng = np.random.default_rng(500000 + s)
        rc, rg = np.empty(n_evaluations), np.empty(n_evaluations)
        for i in range(n_evaluations):
            obj = evaluate_fn(siting_problem.random_individual(rng, problem, n_stations=k))
            rc[i], rg[i] = -obj[0] * 100, obj[1]
        nd_c, nd_g = val.non_dominated_subset(*np.unique(np.column_stack([rc, rg]), axis=0).T)
        rows.append(dict(method="random_search", seed=s, hypervolume=val.hypervolume_2d(nd_c, nd_g),
                         best_coverage_pct=rc.max(), best_gini=rg.min(), front_size=len(nd_c)))
        print(f"  seed {s:2d}: nsga2 HV {rows[-3]['hypervolume']:.2f} (best coverage {rows[-3]['best_coverage_pct']:.2f}%, "
              f"best Gini {rows[-3]['best_gini']:.3f}) | unseeded HV {rows[-2]['hypervolume']:.2f} "
              f"(best coverage {rows[-2]['best_coverage_pct']:.2f}%) | random search HV {rows[-1]['hypervolume']:.2f} "
              f"(best coverage {rows[-1]['best_coverage_pct']:.2f}%, best Gini {rows[-1]['best_gini']:.3f})  "
              f"[{time.time() - ts:.0f} s]", flush=True)

    METHODS = ("nsga2", "nsga2_unseeded", "random_search")
    hv = {m: np.array([r["hypervolume"] for r in rows if r["method"] == m]) for m in METHODS}

    def compare(a, b):
        """Improvement of method a over method b, with a bootstrap interval
        over seeds and a Wilcoxon signed-rank test on per-seed differences."""
        bs = np.random.default_rng(12345)
        ia = bs.integers(0, args.seeds, size=(10000, args.seeds))
        ib = bs.integers(0, args.seeds, size=(10000, args.seeds))
        dist = (hv[a][ia].mean(axis=1) / hv[b][ib].mean(axis=1) - 1) * 100
        d = hv[a] - hv[b]
        w = stats.wilcoxon(hv[a], hv[b]) if args.seeds >= 6 and np.any(d != 0) else None
        return {"improvement_pct": float((hv[a].mean() / hv[b].mean() - 1) * 100),
                "ci95_low": float(np.percentile(dist, 2.5)), "ci95_high": float(np.percentile(dist, 97.5)),
                "wilcoxon_p_value": float(w.pvalue) if w else None,
                "seeds_where_first_is_better": int((d > 0).sum()), "n_seeds": int(args.seeds)}
    improvement = (hv["nsga2"].mean() / hv["random_search"].mean() - 1) * 100
    boot = np.random.default_rng(12345)
    idx = boot.integers(0, args.seeds, size=(10000, args.seeds))
    boot_imp = (hv["nsga2"][idx].mean(axis=1) / hv["random_search"][boot.integers(0, args.seeds, size=(10000, args.seeds))].mean(axis=1) - 1) * 100
    diff = hv["nsga2"] - hv["random_search"]
    wilcoxon = stats.wilcoxon(hv["nsga2"], hv["random_search"]) if args.seeds >= 6 and np.any(diff != 0) else None
    point_hv = {name: float(val.hypervolume_2d(np.array([p["coverage_pct"]]), np.array([p["gini"]])))
                for name, p in (("greedy", greedy), ("exact", exact)) if p}

    summary = {
        "note": ctx.note,
        **ctx.run_record,
        "design": {
            "stations_per_solution": int(k), "n_seeds": int(args.seeds), "n_eligible_sites": int(n_elig),
            "evaluations_per_method_and_seed": int(n_evaluations),
            "metric": "hypervolume in the (coverage %, Gini) plane, reference point (coverage 0 %, Gini 1); "
                      "larger is better, maximum 100",
            "improvement_formula": "100 * (mean HV of nsga2 - mean HV of random_search) / mean HV of random_search",
            "random_search": "random feasible solutions with the same number of stations and the same number of "
                             "evaluations as nsga2; hypervolume of their non-dominated subset",
            "confidence_intervals": "95 %, Student's t over the seeds; improvement: 95 % bootstrap percentile "
                                    "interval, 10,000 resamples of the seeds",
            "test": "Wilcoxon signed-rank test on per-seed hypervolume differences (two-sided)"},
        "hypervolume": {m: mean_ci(v) for m, v in hv.items()},
        "best_coverage_pct": {m: mean_ci([r["best_coverage_pct"] for r in rows if r["method"] == m]) for m in hv},
        "best_gini": {m: mean_ci([r["best_gini"] for r in rows if r["method"] == m]) for m in hv},
        "front_size": {m: mean_ci([r["front_size"] for r in rows if r["method"] == m]) for m in hv},
        "nsga2_improvement_over_random_search_pct": {
            "value": float(improvement), "ci95_low": float(np.percentile(boot_imp, 2.5)),
            "ci95_high": float(np.percentile(boot_imp, 97.5))},
        "comparisons": {"nsga2_unseeded_vs_random_search": compare("nsga2_unseeded", "random_search"),
                        "nsga2_seeded_vs_unseeded": compare("nsga2", "nsga2_unseeded"),
                        "nsga2_seeded_vs_random_search": compare("nsga2", "random_search")},
        "wilcoxon_signed_rank": ({"statistic": float(wilcoxon.statistic), "p_value": float(wilcoxon.pvalue),
                                  "seeds_where_nsga2_is_better": int((diff > 0).sum())} if wilcoxon else None),
        "single_point_methods": {
            "greedy": {"coverage_pct": float(greedy["coverage_pct"]), "gini": float(greedy["gini"]),
                       "hypervolume_of_the_single_point": point_hv["greedy"]},
            "exact_coverage_optimum": ({"coverage_pct": float(exact["coverage_pct"]), "gini": float(exact["gini"]),
                                        "proven_optimal": exact["proven_optimal"],
                                        "hypervolume_of_the_single_point": point_hv["exact"]} if exact else None)},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(f"{out_dir}/statistics_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "hypervolume", "best_coverage_pct", "best_gini", "front_size", "data_type"])
        for r in rows:
            w.writerow([r["method"], r["seed"], repr(float(r["hypervolume"])), repr(float(r["best_coverage_pct"])),
                        repr(float(r["best_gini"])), int(r["front_size"]), ctx.data_type])
    with open(f"{out_dir}/statistics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, key, title in ((axes[0], "hypervolume", "hypervolume (larger is better)"),
                           (axes[1], "best_coverage_pct", "best coverage on the front (%)"),
                           (axes[2], "best_gini", "lowest Gini on the front")):
        data = [[r[key] for r in rows if r["method"] == m] for m in METHODS]
        ax.boxplot(data, tick_labels=["NSGA-II\nseeded", "NSGA-II\nunseeded", "random\nsearch"], widths=0.5)
        if key == "best_coverage_pct":
            ax.axhline(greedy["coverage_pct"], color="#BB4430", linestyle="--", linewidth=1, label="greedy")
            if exact:
                ax.axhline(exact["coverage_pct"], color="black", linestyle=":", linewidth=1, label="exact optimum")
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{args.seeds} seeds, exactly {k} stations per solution ({label})", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/statistics.png", dpi=130)
    plt.close(fig)

    h = summary["hypervolume"]
    print(f"\nhypervolume, mean [95% CI]: nsga2 {h['nsga2']['mean']:.2f} [{h['nsga2']['ci95_low']:.2f}, "
          f"{h['nsga2']['ci95_high']:.2f}] | random search {h['random_search']['mean']:.2f} "
          f"[{h['random_search']['ci95_low']:.2f}, {h['random_search']['ci95_high']:.2f}]")
    for name, c in summary["comparisons"].items():
        print(f"  {name}: {c['improvement_pct']:+.1f}% [{c['ci95_low']:+.1f}%, {c['ci95_high']:+.1f}%], "
              f"Wilcoxon p = {c['wilcoxon_p_value'] if c['wilcoxon_p_value'] is None else format(c['wilcoxon_p_value'], '.2g')}, better on {c['seeds_where_first_is_better']}/{c['n_seeds']}")
    print(f"  unseeded: HV {h['nsga2_unseeded']['mean']:.2f} (sd {h['nsga2_unseeded']['sd']:.2f}) "
          f"[{h['nsga2_unseeded']['ci95_low']:.2f}, {h['nsga2_unseeded']['ci95_high']:.2f}]")
    imp = summary["nsga2_improvement_over_random_search_pct"]
    print(f"improvement of nsga2 over random search: {imp['value']:+.1f}% [{imp['ci95_low']:+.1f}%, {imp['ci95_high']:+.1f}%]"
          + (f"; Wilcoxon p = {summary['wilcoxon_signed_rank']['p_value']:.2g}" if wilcoxon else ""))
    print(f"Wrote {out_dir}/statistics_runs.csv, statistics_summary.json, statistics.png  "
          f"({summary['runtime_seconds']:.0f} s)")


if __name__ == "__main__":
    main()

"""
experiment_search_quality.py  (SYNTHETIC)
-----------------------------------------
Can NSGA-II get beyond the greedy baseline at the coverage end of the
front? Run on the full-size synthetic placeholder problem (about 880
eligible sites, 20-40 stations), 10 seeds per configuration:

  base_60        run_robust as the pipeline used it (60 generations)
  swap_60        + swap mutation (move one station to a nearby free site)
  base_200       200 generations, no swap mutation
  swap_200       200 generations + swap mutation

Two reference points that do not involve NSGA-II:
  greedy              the greedy max-coverage baseline
  greedy + 1-swap     greedy followed by exhaustive single-station swaps
                      (any chosen site for any free eligible site) for as
                      long as one improves coverage. This shows whether
                      greedy can be beaten at all by a simple local search,
                      and by how much.

Every configuration is reported honestly, including when it fails to
beat greedy. Results are written to results/search_quality/.

    python validation_harness/experiment_search_quality.py
"""

import json
import time

import numpy as np

from common import RESULTS_DIR, callbacks, front_cov_gini, siting_problem, val, run_robust
import unit_checks

SEEDS = tuple(range(10))
POP_SIZE = 60
CONFIGS = [
    dict(name="base_60", n_generations=60, swap=False),
    dict(name="swap_60", n_generations=60, swap=True),
    dict(name="base_200", n_generations=200, swap=False),
    dict(name="swap_200", n_generations=200, swap=True),
]
TOL = 1e-9


def one_swap_local_search(individual, problem):
    """Best-improvement single swaps on coverage, until none improves.
    Returns (individual, coverage %, number of swaps made)."""
    ind = individual.copy()
    cover = problem["cover_csr"]
    demand = problem["demand_weight"]
    total = demand.sum()
    n_swaps = 0
    while True:
        selected = np.where(ind == 1)[0]
        counts = np.asarray(cover[selected].sum(axis=0)).ravel()      # how many chosen sites cover each point
        base_cov = demand[counts > 0].sum()
        best_gain, best_move = 0.0, None
        for s in selected:
            # demand that only s covers is lost when s is removed
            row_s = cover.indices[cover.indptr[s]:cover.indptr[s + 1]]
            only_s = row_s[counts[row_s] == 1]
            lost = demand[only_s].sum()
            still = counts.copy()
            still[row_s] -= 1
            gain_if_added = cover @ np.where(still > 0, 0.0, demand)   # per candidate site
            ind[s] = 0
            for c in np.argsort(-gain_if_added)[:50]:
                if ind[c] == 1 or c == s:
                    continue
                if ind[siting_problem.conflicts_of(c, problem)].any():
                    continue
                gain = gain_if_added[c] - lost
                if gain > best_gain + 1e-12:
                    best_gain, best_move = gain, (s, int(c))
                break   # candidates are sorted: the first feasible one is the best for this s
            ind[s] = 1
        if best_move is None:
            return ind, float(base_cov / total * 100), n_swaps
        ind[best_move[0]], ind[best_move[1]] = 0, 1
        n_swaps += 1


def run():
    problem = unit_checks.build_pipeline_problem()
    evaluate_fn, repair_fn = callbacks(problem)

    def init_fn(rng):
        return siting_problem.random_individual(rng, problem)

    def swap_fn(ind, rng):
        return siting_problem.swap_mutation(ind, rng, problem)

    greedy = val.greedy_density_only_baseline(problem, budget=siting_problem.K_MAX)
    ls_ind, ls_cov, ls_swaps = one_swap_local_search(greedy["individual"], problem)
    ls_obj = siting_problem.evaluate(ls_ind, problem)
    assert siting_problem.spacing_feasible(np.where(ls_ind == 1)[0], problem)
    out = {
        "data_type": "SYNTHETIC",
        "note": "Search-quality experiment on the SYNTHETIC placeholder problem -- not Kathmandu results.",
        "n_eligible_sites": int(len(problem["elig_idx"])), "pop_size": POP_SIZE, "seeds": list(SEEDS),
        "greedy": dict(coverage_pct=float(greedy["coverage_pct"]), gini=float(greedy["gini"])),
        "greedy_plus_one_swap_local_search": dict(coverage_pct=float(-ls_obj[0] * 100), gini=float(ls_obj[1]),
                                                   n_swaps=int(ls_swaps)),
        "configs": [],
    }
    print(f"greedy: {greedy['coverage_pct']:.3f}% | greedy + 1-swap local search: "
          f"{-ls_obj[0] * 100:.3f}% after {ls_swaps} swaps")
    for cfg in CONFIGS:
        t0 = time.time()
        rows = []
        for s in SEEDS:
            res = run_robust(len(problem["elig_idx"]), evaluate_fn, repair_fn,
                             heuristic_individual=greedy["individual"], pop_size=POP_SIZE,
                             n_generations=cfg["n_generations"], seed=s, init_fn=init_fn,
                             local_move_fn=swap_fn if cfg["swap"] else None)
            cov, gin, _ = front_cov_gini(res)
            rows.append(dict(seed=s, front_size=int(len(cov)), coverage_max=float(cov.max()),
                             coverage_min=float(cov.min()), gini_min=float(gin.min()),
                             hypervolume=float(val.hypervolume_2d(cov, gin))))
        cmax = np.array([r["coverage_max"] for r in rows])
        hv = np.array([r["hypervolume"] for r in rows])
        gmin = np.array([r["gini_min"] for r in rows])
        summary = dict(
            name=cfg["name"], n_generations=cfg["n_generations"], swap_mutation=cfg["swap"],
            best_coverage_mean=float(cmax.mean()), best_coverage_min=float(cmax.min()),
            best_coverage_max=float(cmax.max()),
            seeds_above_greedy=int((cmax > greedy["coverage_pct"] + TOL).sum()),
            seeds_below_greedy=int((cmax < greedy["coverage_pct"] - TOL).sum()),
            hypervolume_mean=float(hv.mean()), hypervolume_sd=float(hv.std()),
            hypervolume_min=float(hv.min()), hypervolume_max=float(hv.max()),
            best_gini_mean=float(gmin.mean()),
            front_size_mean=float(np.mean([r["front_size"] for r in rows])),
            seconds_per_run=round((time.time() - t0) / len(SEEDS), 1), runs=rows)
        out["configs"].append(summary)
        print(f"{cfg['name']:9s}: best coverage {cmax.mean():.3f}% (min {cmax.min():.3f}, max {cmax.max():.3f}); "
              f"{summary['seeds_above_greedy']}/{len(SEEDS)} seeds above greedy; "
              f"HV {hv.mean():.3f} (sd {hv.std():.3f}); best Gini {gmin.mean():.3f}; "
              f"{summary['seconds_per_run']} s/run")
    out_dir = RESULTS_DIR / "search_quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_dir / 'summary.json'}")
    return out


if __name__ == "__main__":
    run()

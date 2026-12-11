"""
scenario_a_exact.py  (SYNTHETIC)
--------------------------------
Pass criterion (a): on an instance small enough to solve exactly, does
NSGA-II find (nearly) the true Pareto front?

Each instance has 16 candidate sites on a 4 km x 4 km area and a budget
of 3 to 6 stations. That is 14,756 possible subsets, so every one can be
evaluated. The non-dominated subsets among the feasible ones (spacing
respected) are the exact Pareto front. NSGA-II's hypervolume is then
reported as a percentage of the exact front's hypervolume.
"""

from itertools import combinations

import numpy as np

from common import (problem_config, square_grid, gaussian_bumps, run_single,
                    run_merged, front_cov_gini, siting_problem, val)

N_SIDE, CELL_M = 20, 200.0          # 400 demand cells; 200 m cells so the 300 m spacing rule can bind
N_CANDIDATES = 16
K_MIN, K_MAX = 3, 6
POP_SIZE, N_GENERATIONS = 40, 40
INSTANCE_SEEDS = (101, 102, 103)
NSGA_SEEDS = tuple(range(10))
CONFIG = dict(K_MIN=K_MIN, K_MAX=K_MAX, SUITABILITY_PERCENTILE_FLOOR=0)


def build_instance(seed):
    rng = np.random.default_rng(seed)
    xs, ys = square_grid(N_SIDE, CELL_M)
    span = N_SIDE * CELL_M
    centres = rng.uniform(0.2 * span, 0.8 * span, size=(3, 2))
    demand = gaussian_bumps(xs, ys, centres, sigma_m=600.0) + 0.05
    demand = demand * rng.uniform(0.8, 1.2, size=len(xs))
    suitability = rng.uniform(0.3, 1.0, size=len(xs))

    # 12 random candidate cells plus 4 cells adjacent to one of them, so
    # that some pairs are closer than the minimum spacing
    cand = [int(c) for c in rng.choice(len(xs), size=N_CANDIDATES - 4, replace=False)]
    while len(cand) < N_CANDIDATES:
        base = int(rng.choice(cand))
        col = base % N_SIDE
        neighbour = base + (1 if col < N_SIDE - 1 else -1)
        if neighbour not in cand:
            cand.append(neighbour)
    grid_dist = np.full(len(xs), 1e9)
    grid_dist[cand] = 0.0            # only the candidate cells are grid-eligible
    problem = siting_problem.build_problem(xs, ys, demand, suitability, grid_dist)
    assert len(problem["elig_idx"]) == N_CANDIDATES
    return problem


def exact_front(problem):
    """Evaluate every feasible subset of size K_MIN..K_MAX; return the
    non-dominated (coverage %, gini) points."""
    n = len(problem["elig_idx"])
    points, n_feasible, n_total = [], 0, 0
    for k in range(K_MIN, K_MAX + 1):
        for combo in combinations(range(n), k):
            n_total += 1
            idx = np.array(combo)
            if not siting_problem.spacing_feasible(idx, problem):
                continue
            n_feasible += 1
            ind = np.zeros(n, dtype=int)
            ind[idx] = 1
            obj = siting_problem.evaluate(ind, problem)
            points.append((-obj[0] * 100, obj[1]))
    pts = np.unique(np.round(np.array(points), 12), axis=0)
    cov, gin = val.non_dominated_subset(pts[:, 0], pts[:, 1])
    return cov, gin, n_feasible, n_total


def _recall(exact_cov, exact_gin, cov, gin, tol=1e-9):
    found = 0
    for c, g in zip(exact_cov, exact_gin):
        if np.any((np.abs(cov - c) < tol) & (np.abs(gin - g) < tol)):
            found += 1
    return found / len(exact_cov)


def run():
    out = {"data_type": "SYNTHETIC", "config": dict(
        n_candidates=N_CANDIDATES, k_min=K_MIN, k_max=K_MAX, pop_size=POP_SIZE,
        n_generations=N_GENERATIONS, instance_seeds=list(INSTANCE_SEEDS),
        nsga_seeds=list(NSGA_SEEDS)), "instances": []}
    ratios = {"single_run": [], "run_robust": []}
    with problem_config(**CONFIG):
        for iseed in INSTANCE_SEEDS:
            problem = build_instance(iseed)
            ex_cov, ex_gin, n_feasible, n_total = exact_front(problem)
            hv_exact = val.hypervolume_2d(ex_cov, ex_gin)
            inst = dict(instance_seed=iseed, n_subsets=n_total, n_feasible=n_feasible,
                        exact_front_size=int(len(ex_cov)), exact_hypervolume=float(hv_exact),
                        exact_front=[[float(c), float(g)] for c, g in zip(ex_cov, ex_gin)])
            for name, runner in (("single_run", run_single), ("run_robust", run_merged)):
                rs, rec, first_front = [], [], None
                for s in NSGA_SEEDS:
                    cov, gin, _ = front_cov_gini(runner(problem, s, POP_SIZE, N_GENERATIONS))
                    hv = val.hypervolume_2d(cov, gin)
                    assert hv <= hv_exact * (1 + 1e-9), "NSGA-II beat the exact front: enumeration is wrong"
                    rs.append(hv / hv_exact)
                    rec.append(_recall(ex_cov, ex_gin, cov, gin))
                    if first_front is None:
                        first_front = [[float(c), float(g)] for c, g in zip(cov, gin)]
                ratios[name].extend(rs)
                inst[name] = dict(hv_pct_of_exact_mean=float(np.mean(rs) * 100),
                                  hv_pct_of_exact_sd=float(np.std(rs) * 100),
                                  hv_pct_of_exact_min=float(np.min(rs) * 100),
                                  share_of_exact_points_found_mean=float(np.mean(rec)),
                                  front_seed0=first_front)
            out["instances"].append(inst)
            print(f"  (a) instance {iseed}: {n_feasible}/{n_total} feasible subsets, exact front "
                  f"{len(ex_cov)} pts | single {inst['single_run']['hv_pct_of_exact_mean']:.1f}% "
                  f"| run_robust {inst['run_robust']['hv_pct_of_exact_mean']:.1f}% of exact HV")
    out["overall"] = {
        name: dict(hv_pct_of_exact_mean=float(np.mean(r) * 100), hv_pct_of_exact_sd=float(np.std(r) * 100),
                   worst_instance_mean=float(min(i[name]["hv_pct_of_exact_mean"] for i in out["instances"])),
                   share_of_exact_points_found_mean=float(np.mean(
                       [i[name]["share_of_exact_points_found_mean"] for i in out["instances"]])))
        for name, r in ratios.items()}
    out["criterion"] = "mean hypervolume over 10 seeds >= 95% of the exact front's, on every instance"
    out["pass"] = {name: bool(out["overall"][name]["worst_instance_mean"] >= 95.0) for name in ratios}
    return out


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(out["instances"]), figsize=(5 * len(out["instances"]), 4.5))
    for ax, inst in zip(np.atleast_1d(axes), out["instances"]):
        ex = np.array(inst["exact_front"])
        ax.plot(ex[:, 0], ex[:, 1], "k-o", markersize=4, label="exact front (enumeration)")
        for name, style in (("single_run", dict(color="#BB4430", marker="x")),
                            ("run_robust", dict(color="#2A6F97", marker="+"))):
            f = np.array(inst[name]["front_seed0"])
            ax.scatter(f[:, 0], f[:, 1], s=45, zorder=3, label=f"{name}, seed 0 "
                       f"({inst[name]['hv_pct_of_exact_mean']:.1f}% of exact HV, 10-seed mean)", **style)
        ax.set_xlabel("Demand coverage (%)")
        ax.set_ylabel("Gini (lower = more equitable)")
        ax.set_title(f"instance {inst['instance_seed']}")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Scenario (a): NSGA-II vs exact Pareto front (SYNTHETIC test instances)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

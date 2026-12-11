"""
scenario_b_dispersion.py  (SYNTHETIC)
-------------------------------------
Pass criterion (b): do the chosen stations follow the demand?

Two scenarios on the same 14.4 km x 14.4 km area (36 x 36 cells of 400 m,
every cell an eligible site, budget 20-40 stations as in the thesis):

  clustered: demand is two Gaussian "town centres" (sigma 1.5 km) on a
             very low background. Coverage-oriented solutions should sit
             on the two centres.
  uniform:   every cell has the same demand. There is nothing to cluster
             on, so stations should be spread over the whole area.

Metrics, for the highest-coverage solution and the middle ("compromise")
solution of each front:
  share_near_centre  share of chosen stations within 3 km (2 sigma) of a
                     town centre. The two 3 km circles cover 27% of the
                     area, so about 0.27 is what spread-out placement gives.
  mean_dist_centre   mean distance (m) from a station to the nearest centre.
  mnnd               mean nearest-neighbour distance (m) between stations.
  clark_evans        mnnd divided by the value expected for the same number
                     of points placed at random over the area
                     (about 1 = random, below 1 = clustered, above 1 = dispersed).

Pass rule for the numeric part (my operationalisation of "cluster or spread
as expected", fixed before the first run): for the highest-coverage
solution on every seed, share_near_centre >= 0.80 under clustered demand
and at least 0.25 lower under uniform demand. The other numbers are
reported for information; the figure is the visual check.
"""

import numpy as np

from common import (problem_config, square_grid, gaussian_bumps, run_merged,
                    front_cov_gini, siting_problem)

N_SIDE, CELL_M = 36, 400.0
SIGMA_M = 1500.0
NEAR_M = 2 * SIGMA_M
CENTRE_FRACS = ((0.30, 0.30), (0.70, 0.65))
POP_SIZE, N_GENERATIONS = 60, 60
SEEDS = (0, 1, 2)
CONFIG = dict(SUITABILITY_PERCENTILE_FLOOR=0)


def build_scenario(kind):
    xs, ys = square_grid(N_SIDE, CELL_M)
    span = N_SIDE * CELL_M
    centres = np.array([(fx * span, fy * span) for fx, fy in CENTRE_FRACS])
    if kind == "clustered":
        demand = gaussian_bumps(xs, ys, centres, SIGMA_M) + 0.01
    else:
        demand = np.ones(len(xs))
    # suitability carries no information here (near-constant, seeded noise
    # only to break ties), so placement is driven by demand alone
    suitability = 0.5 + 0.01 * np.random.default_rng(7).random(len(xs))
    grid_dist = np.zeros(len(xs))
    problem = siting_problem.build_problem(xs, ys, demand, suitability, grid_dist)
    return xs, ys, demand, centres, problem


def metrics(sx, sy, centres, area_m2):
    n = len(sx)
    d_centre = np.min(np.sqrt((sx[:, None] - centres[None, :, 0]) ** 2 +
                              (sy[:, None] - centres[None, :, 1]) ** 2), axis=1)
    d = np.sqrt((sx[:, None] - sx[None, :]) ** 2 + (sy[:, None] - sy[None, :]) ** 2)
    np.fill_diagonal(d, np.inf)
    mnnd = float(d.min(axis=1).mean()) if n > 1 else float("nan")
    expected_random = 0.5 / np.sqrt(n / area_m2)
    return dict(n_stations=int(n),
                share_near_centre=float(np.mean(d_centre <= NEAR_M)),
                mean_dist_centre_m=float(d_centre.mean()),
                mnnd_m=mnnd,
                clark_evans=float(mnnd / expected_random))


def run():
    area = (N_SIDE * CELL_M) ** 2
    near_area_share = float(len(CENTRE_FRACS) * np.pi * NEAR_M ** 2 / area)
    out = {"data_type": "SYNTHETIC", "config": dict(
        n_side=N_SIDE, cell_m=CELL_M, sigma_m=SIGMA_M, near_m=NEAR_M,
        near_area_share=near_area_share, pop_size=POP_SIZE,
        n_generations=N_GENERATIONS, seeds=list(SEEDS),
        k_min=siting_problem.K_MIN, k_max=siting_problem.K_MAX), "scenarios": {}}
    plot_data = {}
    with problem_config(**CONFIG):
        for kind in ("clustered", "uniform"):
            xs, ys, demand, centres, problem = build_scenario(kind)
            runs = []
            for s in SEEDS:
                cov, gin, inds = front_cov_gini(run_merged(problem, s, POP_SIZE, N_GENERATIONS))
                picks = {"max_coverage": len(cov) - 1, "compromise": len(cov) // 2, "best_equity": 0}
                row = dict(seed=s, front_size=int(len(cov)))
                for name, i in picks.items():
                    sel = problem["elig_idx"][np.where(inds[i] == 1)[0]]
                    row[name] = dict(coverage_pct=float(cov[i]), gini=float(gin[i]),
                                     **metrics(xs[sel], ys[sel], centres, area))
                    if s == SEEDS[0]:
                        plot_data[(kind, name)] = (xs[sel], ys[sel])
                runs.append(row)
                mc = row["max_coverage"]
                print(f"  (b) {kind:9s} seed {s}: front {len(cov):3d} | max-coverage solution: "
                      f"share near centre {mc['share_near_centre']:.2f}, "
                      f"mean dist {mc['mean_dist_centre_m']:.0f} m, Clark-Evans {mc['clark_evans']:.2f}")
            out["scenarios"][kind] = runs
            plot_data[kind] = (xs, ys, demand, centres)

    def mean_of(kind, sol, key):
        return float(np.mean([r[sol][key] for r in out["scenarios"][kind]]))

    out["summary"] = {sol: {kind: {k: mean_of(kind, sol, k) for k in
                                   ("share_near_centre", "mean_dist_centre_m", "mnnd_m", "clark_evans",
                                    "coverage_pct", "gini")}
                            for kind in ("clustered", "uniform")}
                      for sol in ("max_coverage", "compromise", "best_equity")}
    per_seed = [(c["max_coverage"]["share_near_centre"], u["max_coverage"]["share_near_centre"])
                for c, u in zip(out["scenarios"]["clustered"], out["scenarios"]["uniform"])]
    out["criterion"] = ("highest-coverage solution, every seed: share_near_centre >= 0.80 under "
                        "clustered demand and at least 0.25 lower under uniform demand")
    out["pass"] = bool(all(c >= 0.80 and (c - u) >= 0.25 for c, u in per_seed))
    return out, plot_data


def plot(plot_data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, kind in zip(axes, ("clustered", "uniform")):
        xs, ys, demand, centres = plot_data[kind]
        ax.scatter(xs, ys, c=demand, cmap="Greys", s=12, marker="s", vmin=0, vmax=max(demand.max(), 1e-9) * 1.3)
        for name, style in (("max_coverage", dict(c="crimson", marker="^", label="highest-coverage solution")),
                            ("compromise", dict(c="#2A6F97", marker="o", label="compromise solution"))):
            sx, sy = plot_data[(kind, name)]
            ax.scatter(sx, sy, s=42, edgecolor="black", linewidth=0.5, **style)
        for cx, cy in centres:
            ax.add_patch(plt.Circle((cx, cy), NEAR_M, fill=False, linestyle="--", color="gray"))
        ax.set_title(f"{kind} demand (seed {SEEDS[0]})")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Scenario (b): placements under clustered vs uniform demand (SYNTHETIC test scenarios)\n"
                 "dashed circles: 3 km around each demand centre")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

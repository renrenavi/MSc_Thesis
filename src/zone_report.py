"""
zone_report.py
--------------
Coverage rate of every equity zone (municipality on real data) for chosen
solutions of the Pareto front: the numbers behind the Gini objective.

Two rates are reported for each zone:

  demand rate       covered demand / the zone's total demand. Demand is the
                    weighted population-and-POI surface the optimiser
                    maximises coverage of. THIS is the rate the Gini
                    objective is computed on (siting_problem.zone_coverage_gini).
  population rate   covered residents / the zone's total residents. Easier
                    to explain ("share of people within the service radius
                    of a station"); reported next to the demand rate and
                    with its own Gini, for comparison.

"Covered" means within the straight-line service radius of at least one
selected station. A zone is left out of the Gini only if its total demand
(or, for the population Gini, its population) is zero. A populated zone
that no station can reach stays in, at a rate of 0.
"""

import csv

import numpy as np

import siting_problem


def zone_rates(individual, problem, population, zone_names=None):
    """Per-zone rates for one solution. Returns (rows, summary)."""
    selected = np.where(individual == 1)[0]
    covered = siting_problem.covered_mask(selected, problem)
    zone_id, n_zones = problem["zone_id"], problem["n_zones"]
    demand = problem["demand_weight"]
    in_zone = zone_id >= 0
    z = zone_id[in_zone]

    def per_zone(values):
        return np.bincount(z, weights=values[in_zone], minlength=n_zones)

    demand_total, demand_cov = per_zone(demand), per_zone(demand * covered)
    pop_total, pop_cov = per_zone(population), per_zone(population * covered)
    cells = np.bincount(z, minlength=n_zones)
    elig_zone = zone_id[problem["elig_idx"]]
    eligible = np.bincount(elig_zone[elig_zone >= 0], minlength=n_zones)
    sel_zone = elig_zone[selected]
    stations = np.bincount(sel_zone[sel_zone >= 0], minlength=n_zones)

    demand_rate = np.where(demand_total > 0, demand_cov / np.maximum(demand_total, 1e-12), np.nan)
    pop_rate = np.where(pop_total > 0, pop_cov / np.maximum(pop_total, 1e-12), np.nan)
    rows = []
    for k in range(n_zones):
        rows.append(dict(
            zone=zone_names[k] if zone_names else f"zone {k}",
            cells=int(cells[k]), eligible_sites=int(eligible[k]), stations=int(stations[k]),
            population=float(pop_total[k]), share_of_population=float(pop_total[k] / max(pop_total.sum(), 1e-12)),
            population_covered=float(pop_cov[k]), population_coverage_rate=float(pop_rate[k]),
            share_of_demand=float(demand_total[k] / max(demand_total.sum(), 1e-12)),
            demand_coverage_rate=float(demand_rate[k]),
            in_gini=bool(demand_total[k] > 0)))
    summary = dict(
        n_stations=int(len(selected)),
        demand_coverage_pct=float(demand_cov.sum() / max(demand.sum(), 1e-12) * 100),
        population_coverage_pct=float((population * covered).sum() / max(population.sum(), 1e-12) * 100),
        gini_of_demand_rates=float(siting_problem.gini(demand_rate[demand_total > 0])),
        gini_of_population_rates=float(siting_problem.gini(pop_rate[pop_total > 0])),
        zones_in_gini=int((demand_total > 0).sum()),
        zones_with_population=int((pop_total > 0).sum()),
        zones_with_rate_zero=int(((demand_total > 0) & (demand_cov <= 0)).sum()),
        zones_without_eligible_site=int((eligible == 0).sum()))
    return rows, summary


def pick_solutions(pareto_individuals, coverage_pct, gini_vals):
    """The three solutions reported: both ends of the front and the middle
    one. Inputs must be sorted by coverage, as the runners keep them."""
    n = len(pareto_individuals)
    return [("highest_coverage", n - 1), ("compromise", n // 2), ("most_equitable", int(np.argmin(gini_vals)))]


def write_report(pareto_individuals, coverage_pct, gini_vals, problem, population, xs, ys, out_dir, label,
                 data_type, zone_names=None):
    """Writes municipality_coverage_rates.csv and .png; returns a dict for
    the run summary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = pick_solutions(pareto_individuals, coverage_pct, gini_vals)
    out = {}
    fields = ["solution", "zone", "cells", "eligible_sites", "stations", "population", "share_of_population",
              "population_covered", "population_coverage_rate", "share_of_demand", "demand_coverage_rate",
              "in_gini", "data_type"]
    fig, axes = plt.subplots(1, len(picks), figsize=(7 * len(picks), 7.5), sharex=True, sharey=True)
    size = max(0.4, 2400.0 / np.sqrt(len(xs)) / 6)
    with open(f"{out_dir}/municipality_coverage_rates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ax, (name, idx) in zip(np.atleast_1d(axes), picks):
            ind = pareto_individuals[idx]
            rows, summary = zone_rates(ind, problem, population, zone_names)
            for r in rows:
                writer.writerow({**{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()},
                                 "solution": name, "data_type": data_type})
            out[name] = dict(front_coverage_pct=float(coverage_pct[idx]), front_gini=float(gini_vals[idx]), **summary)
            rate = np.array([r["population_coverage_rate"] for r in rows])
            zone_id = problem["zone_id"]
            cell_rate = np.where(zone_id >= 0, rate[np.maximum(zone_id, 0)], np.nan)
            sc = ax.scatter(xs, ys, c=cell_rate, cmap="YlGnBu", vmin=0, vmax=max(0.05, np.nanmax(rate)),
                            s=size, marker="s", linewidths=0)
            sel = problem["elig_idx"][np.where(ind == 1)[0]]
            ax.scatter(xs[sel], ys[sel], c="crimson", s=22, marker="^", edgecolor="black", linewidth=0.3)
            ax.set_title(f"{name.replace('_', ' ')}: {summary['population_coverage_pct']:.1f}% of residents covered\n"
                         f"Gini of demand rates {summary['gini_of_demand_rates']:.3f}, "
                         f"of population rates {summary['gini_of_population_rates']:.3f}", fontsize=10)
            ax.set_aspect("equal")
            plt.colorbar(sc, ax=ax, shrink=0.7, label="share of the zone's residents covered")
    fig.suptitle(f"Coverage rate by zone, three solutions of the front ({label})")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/municipality_coverage_rates.png", dpi=130)
    plt.close(fig)
    return out

"""
final_report_figures.py
-----------------------
The numbers and figures of the final-run report that the runners do not write
themselves. Reads a finished final run (run_pipeline.py, Phase 5), rebuilds
the same layers and demand, checks that the rebuilt problem reproduces the
run's own numbers, and writes:

  <run>/report_extras.json   today's 74 sites (residents covered, which front
                             layouts dominate them), stations in Kathmandu
                             Metropolitan City per layout, the municipalities
                             no site can serve at 1 / 2.5 / 5 km, and how many
                             compromise stations a previous run shares
  <fig-dir>/figure_5_1_*.png Pareto front with the three layouts and today
  <fig-dir>/figure_5_2_*.png compromise layout over mean suitability
  <fig-dir>/figure_5_3_*.png share of residents covered per municipality

Usage: python scripts/final_report_figures.py --run outputs/final_100m
           --weights data/compiled/expert_ahp_aggregate.json
           --previous outputs/final_100m_E1_2026-11-05 --fig-dir docs/figures
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, "src")
import fuzzy_ahp  # noqa: E402
import real_data  # noqa: E402
import run_setup  # noqa: E402
import siting_problem  # noqa: E402
import validation as val  # noqa: E402
import zone_report  # noqa: E402
from geo_utils import wgs84_to_utm45n  # noqa: E402

KMC = "Kathmandu Metropolitan City"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0dc"
LAYOUTS = {  # colour and marker follow the layout in every figure
    "highest_coverage": dict(name="Highest coverage", color="#2a78d6", marker="s"),
    "compromise": dict(name="Compromise", color="#eb6834", marker="^"),
    "most_equitable": dict(name="Most equitable", color="#1baf7a", marker="o"),
}
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#9ec3ee", "#2a78d6", "#0f3a70"])


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)


def within(a, b, metres):
    """How many rows of a have a row of b within this distance."""
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return int((d.min(1) <= metres + 1e-6).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="outputs/final_100m")
    ap.add_argument("--previous", default="outputs/final_100m_E1_2026-11-05")
    ap.add_argument("--fig-dir", default="docs/figures")
    run_setup.add_arguments(ap)
    args = ap.parse_args()
    args.data, args.final = "real", True
    args.cell_size = args.cell_size or 100
    args.out_dir = args.run
    run, figs = Path(args.run), Path(args.fig_dir)
    figs.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    phase5 = json.loads((run / "phase5_summary.json").read_text(encoding="utf-8"))
    front = pd.read_csv(run / "pareto_front.csv")
    sites = pd.read_csv(run / "pareto_front_sites.csv")
    comp = pd.read_csv(run / "compromise_sites.csv")
    rates = pd.read_csv(run / "municipality_coverage_rates.csv")
    label = summary["data_type"]

    # ---- rebuild the problem and check it against the run ----
    ctx = run_setup.prepare(args)
    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    assert ctx.data_type == label, (ctx.data_type, label)
    mean_suit = fuzzy_ahp.suitability_surface(layers["criterion_layers"],
                                              fuzzy_ahp.monte_carlo_weights(n_iter=1000)[0])[0]
    demand, population = ctx.demand(), np.asarray(layers["population_raw"], dtype=float)
    problem = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
    assert len(problem["elig_idx"]) == summary["n_eligible_sites"]
    pos = {int(c): k for k, c in enumerate(problem["elig_idx"])}
    individuals = []
    for s in range(len(front)):
        ind = np.zeros(len(problem["elig_idx"]), dtype=int)
        ind[[pos[int(c)] for c in sites[sites.solution == s].cell_index]] = 1
        individuals.append(ind)
    cov, gini = front.coverage_pct.to_numpy(), front.gini.to_numpy()
    picks = dict(zone_report.pick_solutions(individuals, cov, gini))

    layouts = {}
    for name, k in picks.items():
        rows, s = zone_report.zone_rates(individuals[k], problem, population, layers["zone_names"])
        assert abs(s["demand_coverage_pct"] - cov[k]) < 1e-6 and abs(s["gini_of_demand_rates"] - gini[k]) < 1e-6
        layouts[name] = dict(
            front_index=int(k), coverage_pct=s["demand_coverage_pct"], gini=s["gini_of_demand_rates"],
            residents_covered=float(sum(r["population_covered"] for r in rows)),
            residents_covered_pct=s["population_coverage_pct"], n_stations=s["n_stations"],
            stations_in_kmc=next(r["stations"] for r in rows if r["zone"] == KMC),
            stations_by_municipality={r["zone"]: r["stations"] for r in rows if r["stations"]},
            municipalities_at_zero=s["zones_with_rate_zero"])

    # ---- today's 74 sites ----
    ex, ey = layers["existing_stations_xy"]
    ex_cov, ex_gini = val.coverage_and_gini_for_points(ex, ey, xs, ys, demand, problem["zone_id"],
                                                       problem["n_zones"])
    assert abs(ex_cov - summary["existing_sites"]["coverage_pct"]) < 1e-6
    d = np.full(len(xs), np.inf)
    for x, y in zip(ex, ey):
        d = np.minimum(d, np.hypot(xs - x, ys - y))
    covered = d <= siting_problem.SERVICE_RADIUS_M
    dominating = np.where((cov >= ex_cov) & (gini <= ex_gini) & ((cov > ex_cov) | (gini < ex_gini)))[0]
    today_muni = pd.read_csv("data/compiled/charger_sites.csv").municipality
    today = dict(n_sites=int(len(ex)), coverage_pct=float(ex_cov), gini=float(ex_gini),
                 residents_covered=float(population[covered].sum()),
                 residents_covered_pct=float(population[covered].sum() / population.sum() * 100),
                 sites_in_kmc=int((today_muni == KMC).sum()),
                 front_layouts_dominating_it=[dict(front_index=int(k), coverage_pct=float(cov[k]),
                                                   gini=float(gini[k])) for k in dominating],
                 dominated_by_named_layout={n: bool(k in dominating) for n, k in picks.items()})

    # ---- grid-proximity proxy ----
    zone_id, names = problem["zone_id"], layers["zone_names"]
    zdemand = np.bincount(zone_id[zone_id >= 0], weights=demand[zone_id >= 0], minlength=len(names))
    proxy_rows, base_proxy = [], siting_problem.GRID_PROXIMITY_PROXY_M
    for proxy in (1000.0, 2500.0, 5000.0):
        siting_problem.GRID_PROXIMITY_PROXY_M = proxy
        p = siting_problem.build_problem(xs, ys, demand, mean_suit, layers["grid_dist_m"])
        z = zone_id[p["elig_idx"]]
        n_elig = np.bincount(z[z >= 0], minlength=len(names))
        row = next(r for r in phase5["sensitivity_analysis"]
                   if r["param"] == "grid_proximity_proxy_m" and r["value"] == proxy)
        assert row["n_eligible"] == len(p["elig_idx"])
        proxy_rows.append(dict(proxy_m=proxy, eligible_sites=len(p["elig_idx"]),
                               unservable_municipalities=[n for n, e, q in zip(names, n_elig, zdemand)
                                                          if e == 0 and q > 0],
                               coverage_max_pct=row["coverage_max"], lowest_gini=row["gini_min"]))
    siting_problem.GRID_PROXIMITY_PROXY_M = base_proxy

    # ---- shared with the previous compromise ----
    prev = pd.read_csv(Path(args.previous) / "compromise_sites.csv")
    a = comp[["x_utm45n_m", "y_utm45n_m"]].to_numpy(float)
    b = prev[["x_utm45n_m", "y_utm45n_m"]].to_numpy(float)
    shared = dict(previous=args.previous, n_new=len(a), n_previous=len(b),
                  exact_cell=int(len(set(comp.cell_index) & set(prev.cell_index))),
                  new_with_previous_within_500m=within(a, b, 500), new_with_previous_within_1km=within(a, b, 1000),
                  previous_with_new_within_500m=within(b, a, 500), previous_with_new_within_1km=within(b, a, 1000))

    extras = dict(data_type=label, note=summary["note"], layouts=layouts, today=today,
                  grid_proximity_proxy=proxy_rows, compromise_shared_with_previous=shared,
                  service_radius_m=float(siting_problem.SERVICE_RADIUS_M),
                  residents_total_on_grid=float(population.sum()))
    (run / "report_extras.json").write_text(json.dumps(extras, indent=2), encoding="utf-8")
    print(json.dumps(extras, indent=2))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK})

    # ---- Figure 5.1 ----
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    ax.plot(cov, gini, "-", color="#a9a8a2", lw=1.2, zorder=2)
    ax.plot(cov, gini, "o", color="#a9a8a2", ms=3.5, zorder=2, label=f"Pareto front ({len(cov)} layouts)")
    place = {"highest_coverage": (-12, 0, "right"), "compromise": (12, -12, "left"),
             "most_equitable": (12, -14, "left")}
    for n, k in picks.items():
        st = LAYOUTS[n]
        ax.plot(cov[k], gini[k], st["marker"], color=st["color"], ms=10, mec="white", mew=1.2, zorder=4,
                label=st["name"], ls="none")
        dx, dy, ha = place[n]
        ax.annotate(f"{st['name']}\n{cov[k]:.1f}%, Gini {gini[k]:.3f}", (cov[k], gini[k]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=8)
    ax.plot(ex_cov, ex_gini, "D", color=INK, ms=9, mec="white", mew=1.2, zorder=4, ls="none",
            label=f"Today's {len(ex)} sites")
    ax.annotate(f"Today's {len(ex)} sites\n{ex_cov:.1f}%, Gini {ex_gini:.3f}", (ex_cov, ex_gini), xytext=(-12, 8),
                textcoords="offset points", ha="right", va="center", fontsize=8)
    ax.set_xlabel("Demand covered within 500 m (%)")
    ax.set_ylabel("Gini of municipal coverage rates (lower = more equal)")
    ax.grid(color=GRID, lw=0.6)
    ax.margins(x=0.07, y=0.14)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title(f"{label}; 100 m grid", fontsize=8, color=MUTED, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(figs / "figure_5_1_pareto_front.png", dpi=300)
    plt.close(fig)

    # ---- Figure 5.2 ----
    cell = siting_problem.GRID_CELL_SIZE_M
    cx, cy = np.rint((xs - xs.min()) / cell).astype(int), np.rint((ys - ys.min()) / cell).astype(int)
    img = np.full((cy.max() + 1, cx.max() + 1), np.nan)
    img[cy, cx] = mean_suit
    ext = [(xs.min() - cell / 2) / 1e3, (xs.max() + cell / 2) / 1e3,
           (ys.min() - cell / 2) / 1e3, (ys.max() + cell / 2) / 1e3]
    lines = []
    for m in real_data.study_area_municipalities()[0]:
        for polygon in m["feature"]["geometry"]["coordinates"]:
            for ring in polygon:
                ring = np.asarray(ring)
                lines.append(np.column_stack(wgs84_to_utm45n(ring[:, 0], ring[:, 1])) / 1e3)
    fig, ax = plt.subplots(figsize=(6.6, 7.6))
    im = ax.imshow(img, origin="lower", extent=ext, cmap=BLUES, interpolation="nearest")
    ax.add_collection(LineCollection(lines, colors="#6f6e69", linewidths=0.6))
    ax.plot(ex / 1e3, ey / 1e3, "x", color=INK, ms=4.5, mew=1.1, ls="none", label=f"Today's {len(ex)} sites", zorder=4)
    ax.plot(comp.x_utm45n_m / 1e3, comp.y_utm45n_m / 1e3, "^", color=LAYOUTS["compromise"]["color"], ms=7.5,
            mec="white", mew=0.8, ls="none", label=f"Compromise layout ({len(comp)} stations)", zorder=5)
    ax.plot([], [], "-", color="#6f6e69", lw=0.8, label=f"Municipality boundary ({len(names)})")
    ax.set_aspect("equal")
    ax.set_xlabel("UTM 45N easting (km)")
    ax.set_ylabel("UTM 45N northing (km)")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Mean suitability (Fuzzy AHP, 1,000 Monte Carlo runs)")
    cb.outline.set_visible(False)
    ax.set_title(f"{label}; 100 m grid", fontsize=8, color=MUTED, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(figs / "figure_5_2_compromise_layout.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 5.3 ----
    table = rates.pivot(index="zone", columns="solution", values="population_coverage_rate") * 100
    base = rates[rates.solution == "compromise"].set_index("zone")
    order = base.sort_values("population").index
    yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    ax.hlines(yy, table.loc[order].min(axis=1), table.loc[order].max(axis=1), color="#c9c8c3", lw=1.6, zorder=1)
    # small vertical offsets so equal values do not hide each other
    for n, off in (("highest_coverage", 0.24), ("compromise", 0.0), ("most_equitable", -0.24)):
        st = LAYOUTS[n]
        ax.plot(table.loc[order, n], yy + off, st["marker"], color=st["color"], ms=6, mec="white", mew=0.6, ls="none",
                label=st["name"], zorder=3, clip_on=False)
    short = [z.replace(" Metropolitan City", " MC").replace(" Municipality", "")
             + (" *" if base.loc[z, "eligible_sites"] == 0 else "") + f"  ({base.loc[z, 'population'] / 1e3:,.0f}k)"
             for z in order]
    ax.set_yticks(yy, short)
    ax.set_xlim(left=0)
    ax.set_xlabel("Residents within 500 m of a station (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title(f"{label}; 100 m grid\n* no eligible site (2.5 km grid-proximity proxy and suitability floor)\n"
                 "residents in brackets", fontsize=8, color=MUTED, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(figs / "figure_5_3_municipal_coverage.png", dpi=300)
    plt.close(fig)
    print(f"Wrote {run / 'report_extras.json'} and three figures in {figs}")


if __name__ == "__main__":
    main()

"""
phase8_plausibility.py
----------------------
Do the suitability scores agree with where chargers have actually been
built? (external plausibility check, suggested by AHP expert E1)

The grid cell holding each of today's charger sites
(data/compiled/charger_sites.csv) is looked up on the suitability surface.
The sites' mean and median score are compared with those of N random sets
of cells of the same size, drawn without replacement from a reference pool:

  all_study_area   every cell of the study area
  eligible         the optimiser's candidate cells (grid-proximity proxy and
                   suitability floor), recomputed for each surface
  proxy_only       cells within the grid-proximity proxy, no suitability floor

One-sided p-value: (k + 1) / (N + 1), where k random sets score at least as
high as the real sites.

Circularity: the station_redundancy criterion is the distance from these very
sites, so it lowers their score by construction. The version with that
criterion removed and the other weights renormalised is the headline.

What this cannot show: operators site chargers where customers already are,
and they may be wrong, so agreement is plausibility, not proof that the
surface is right. Random cells are drawn independently while real sites
cluster, so the p-values overstate the evidence; read the effect sizes and
the within-municipality test as well.

Usage:
  python phase8_plausibility.py [--weights FILE] [--cell-size 100] [--out-dir ...]
--weights is the option every runner shares (src/run_setup.py): the expert
aggregate or a sensitivity case. The weights are the Monte Carlo mean, as in
run_pipeline.py.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import rankdata

sys.path.insert(0, "src")
import fuzzy_ahp
import real_data
import run_setup
import siting_problem
from geo_utils import wgs84_to_utm45n

REDUNDANCY = "station_redundancy"
HEADLINE = "without_redundancy"
CONFIRMED = "confirmed by 2+ sources"


def cell_lookup(xs, ys, cell):
    """Maps projected points to the study-area cell holding them (-1 outside)."""
    tree = cKDTree(np.column_stack([xs, ys]))

    def lookup(x, y):
        d, i = tree.query(np.column_stack([x, y]), p=np.inf)
        return np.where(d <= cell / 2.0, i, -1)
    return lookup


def surface(layers, weights, drop=None):
    """Weighted sum of the criterion layers, renormalised if one is dropped."""
    use = [k for k, c in enumerate(fuzzy_ahp.CRITERIA) if c != drop]
    w = weights[use] / weights[use].sum()
    return np.column_stack([layers[fuzzy_ahp.CRITERIA[k]] for k in use]) @ w, \
        {fuzzy_ahp.CRITERIA[k]: float(v) for k, v in zip(use, w)}


def draw_sets(pool, n, n_sets, rng):
    """n_sets uniform samples of n cells without replacement. Drawn with
    replacement and redrawn where a set repeats a cell (exact, and fast on
    the 100 m grid, where rng.choice(replace=False) shuffles the whole pool
    for every set)."""
    pool = np.asarray(pool)
    if n * n > len(pool):          # repeats would be common: draw each set directly
        return np.stack([rng.choice(pool, size=n, replace=False) for _ in range(n_sets)])
    idx = rng.integers(0, len(pool), size=(n_sets, n))
    while True:
        s = np.sort(idx, axis=1)
        bad = np.where((s[:, 1:] == s[:, :-1]).any(axis=1))[0]
        if len(bad) == 0:
            return pool[idx]
        idx[bad] = rng.integers(0, len(pool), size=(len(bad), n))


def compare(values, sites, sets):
    """Real sites against the random sets on one layer."""
    out = {}
    for name, fn in (("mean", np.mean), ("median", np.median)):
        obs = float(fn(values[sites]))
        null = fn(values[sets], axis=1)
        k = int((null >= obs).sum())
        sd = float(null.std(ddof=1))
        out[name] = dict(observed=obs, random_mean=float(null.mean()), random_sd=sd,
                         difference=obs - float(null.mean()),
                         standardised_effect=(obs - float(null.mean())) / sd if sd > 0 else None,
                         percentile=float((null < obs).mean() * 100),
                         p_one_sided=(k + 1) / (len(null) + 1), k=k)
    return out


def prob_superiority(values, sites, pool):
    """Chance that a real site outscores a random pool cell (0.5 = no
    difference); the Mann-Whitney statistic divided by its maximum."""
    a, b = values[sites], values[pool]
    r = rankdata(np.concatenate([a, b]))[:len(a)]
    return float((r.sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def test_on_pool(values, sites, pool, n_sets, rng):
    """Only the sites inside the pool are compared, so both sides come from
    the same set of cells."""
    inside = sites[np.isin(sites, pool)]
    sets = draw_sets(pool, len(inside), n_sets, rng)
    res = compare(values, inside, sets)
    res.update(pool_size=int(len(pool)), n_sites_in_pool=int(len(inside)),
               prob_site_beats_random_cell=prob_superiority(values, inside, pool))
    return res, inside, sets


def within_zone_sets(zone_id, sites, n_sets, rng):
    """Random sets holding the same number of cells per municipality as the
    real sites: is a site better than other places in the same municipality?"""
    parts = []
    for z, n in zip(*np.unique(zone_id[sites], return_counts=True)):
        parts.append(draw_sets(np.where(zone_id == z)[0], int(n), n_sets, rng))
    return np.concatenate(parts, axis=1)


def poi_check(lookup, layers, site_cells, n_cells):
    """Does the POI layer contain the chargers themselves, or fuel stations
    that may share a location with them? Returns a report and the POI layer
    rebuilt without fuel stations and charging stations."""
    rows, seen = [], set()
    for r in real_data._read_csv(real_data.FILES["pois"]):
        key = (r["osm_type"], r["osm_id"])
        if key not in seen and real_data.is_ev_relevant(r):
            seen.add(key)
            rows.append(r)
    all_rows = real_data._read_csv(real_data.FILES["pois"])
    x, y = wgs84_to_utm45n(np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows]))
    cells = lookup(x, y)
    fuel = np.array([r["amenity"] == "fuel" for r in rows])
    charging = np.array([r["amenity"] == "charging_station" for r in rows])
    named = np.array([bool(re.search(r"charg|\bev\b", r["name"] or "", re.I)) for r in rows])
    counts = np.bincount(cells[cells >= 0], minlength=n_cells).astype(float)
    fuel_counts = np.bincount(cells[(cells >= 0) & fuel], minlength=n_cells)
    keep = (cells >= 0) & ~fuel & ~charging
    trimmed = np.bincount(cells[keep], minlength=n_cells).astype(float)
    site_set = np.unique(site_cells)
    report = dict(
        poi_counted_in_study_area=int(counts.sum()),
        reproduces_poi_layer_of_the_loader=bool(np.array_equal(counts, layers["poi_count"])),
        poi_count_difference_from_loader=int(np.abs(counts - layers["poi_count"]).sum()),
        charging_station_rows_in_raw_file=int(sum(r["amenity"] == "charging_station" for r in all_rows)),
        charging_stations_counted=int(charging.sum()),
        counted_pois_with_charging_or_ev_in_name=sorted({r["name"] for r, m in zip(rows, named) if m}),
        fuel_stations_counted=int(fuel.sum()),
        fuel_share_of_counted_pois=float(fuel.mean()),
        site_cells_with_a_fuel_station=int((fuel_counts[site_set] > 0).sum()),
        site_cells=int(len(site_set)),
        share_of_site_cells_with_a_fuel_station=float((fuel_counts[site_set] > 0).mean()),
        share_of_all_cells_with_a_fuel_station=float((fuel_counts > 0).mean()),
        mean_poi_count_in_site_cells=float(counts[site_set].mean()),
        mean_poi_count_all_cells=float(counts.mean()),
    )
    return report, np.log1p(trimmed)


def main():
    ap = argparse.ArgumentParser(description="Phase 8: suitability of today's charger sites")
    run_setup.add_arguments(ap)
    ap.set_defaults(data="real")
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261102)
    args = ap.parse_args()
    if args.data != "real":
        raise SystemExit("this check compares with real charger sites; it runs on --data real only")

    t0 = time.time()
    ctx = run_setup.prepare(args)
    xs, ys, layers = ctx.xs, ctx.ys, ctx.layers
    crit = layers["criterion_layers"]
    cell = siting_problem.GRID_CELL_SIZE_M
    n_sets = args.permutations
    rng = np.random.default_rng(args.seed)

    _, weights, _ = fuzzy_ahp.monte_carlo_weights(n_iter=1000)
    data_type, suffix = ctx.data_type, ""
    method = (f"file {args.weights}" if args.weights else "placeholder comparisons") + (
        "" if fuzzy_ahp.FIXED_WEIGHTS is not None else f", {fuzzy_ahp.DEFAULT_WEIGHT_METHOD}, Monte Carlo mean")
    print(f"*** {data_type} ***")

    # ---------- 1. the charger sites on the grid ----------
    lookup = cell_lookup(xs, ys, cell)
    records = real_data._read_csv(real_data.FILES["stations"])
    x, y = wgs84_to_utm45n(np.array([float(r["lon"]) for r in records]), np.array([float(r["lat"]) for r in records]))
    all_cells = lookup(x, y)
    inside = all_cells >= 0
    sites = all_cells[inside]
    confirmed = np.array([r["verification_status"] == CONFIRMED for r in records])
    print(f"    {len(records)} sites: {inside.sum()} in the study area, {len(np.unique(sites))} distinct cells")

    # ---------- surfaces, with and without the circular criterion ----------
    poi_report, poi_trimmed = poi_check(lookup, layers, sites, len(xs))
    trimmed_layers = dict(crit, poi_density=real_data._minmax(poi_trimmed))
    variants = {}
    for name, lay, drop in (("all_5_criteria", crit, None), (HEADLINE, crit, REDUNDANCY),
                            ("without_redundancy_no_fuel_or_charging_poi", trimmed_layers, REDUNDANCY)):
        variants[name] = dict(zip(("values", "weights"), surface(lay, weights, drop)))

    grid_ok = layers["grid_dist_m"] <= siting_problem.GRID_PROXIMITY_PROXY_M
    floor = siting_problem.SUITABILITY_PERCENTILE_FLOOR
    all_pool = np.arange(len(xs))

    def eligible_of(values):
        return np.where(grid_ok & (values >= np.percentile(values, floor)))[0]

    base = variants["all_5_criteria"]["values"]
    eligible_base = eligible_of(base)

    # ---------- 2 and 3. permutation tests ----------
    results, hist = {}, {}
    for name, v in variants.items():
        values = v["values"]
        elig = eligible_of(values)
        pools = dict(all_study_area=all_pool, eligible=elig, proxy_only=np.where(grid_ok)[0])
        results[name] = dict(weights=v["weights"], sites_below_suitability_floor=int(
            (values[sites] < np.percentile(values, floor)).sum()), pools={})
        for pool_name, pool in pools.items():
            res, in_pool, sets = test_on_pool(values, sites, pool, n_sets, rng)
            results[name]["pools"][pool_name] = res
            if pool_name != "proxy_only":
                hist[(name, pool_name)] = (values[sets].mean(axis=1), float(values[in_pool].mean()), len(in_pool))
            if pool_name == "eligible":
                # every in-study site, including those the filter removes,
                # against the eligible pool: the harder comparison
                results[name]["all_in_study_sites_vs_eligible_pool"] = compare(
                    values, sites, draw_sets(pool, len(sites), n_sets, rng))
            m = res["mean"]
            print(f"    {name:42s} {pool_name:15s} n={len(in_pool):2d} mean {m['observed']:.3f} vs "
                  f"{m['random_mean']:.3f}, pct {m['percentile']:5.1f}, p={m['p_one_sided']:.4f}, "
                  f"z={m['standardised_effect']:.2f}")

    # ---------- robustness of the headline ----------
    values = variants[HEADLINE]["values"]
    zone_id = layers["zone_id"]
    robustness = {
        "same_number_of_cells_per_municipality": compare(values, sites, within_zone_sets(zone_id, sites, n_sets, rng)),
    }
    distinct = np.unique(sites)
    robustness["one_site_per_cell"] = dict(n=int(len(distinct)), **compare(
        values, distinct, draw_sets(all_pool, len(distinct), n_sets, rng)))
    conf = all_cells[inside & confirmed]
    robustness["only_sites_confirmed_by_2_sources"] = dict(n=int(len(conf)), **compare(
        values, conf, draw_sets(all_pool, len(conf), n_sets, rng)))

    # ---------- 4. each criterion separately ----------
    per_criterion = {}
    for pool_name, pool in (("all_study_area", all_pool), ("eligible", eligible_base)):
        in_pool = sites[np.isin(sites, pool)]
        sets = draw_sets(pool, len(in_pool), n_sets, rng)
        per_criterion[pool_name] = {c: compare(crit[c], in_pool, sets)["mean"] for c in fuzzy_ahp.CRITERIA}
        print(f"    per criterion, {pool_name}: " + ", ".join(
            f"{c} {per_criterion[pool_name][c]['percentile']:.1f}" for c in fuzzy_ahp.CRITERIA))

    # ---------- outputs ----------
    out = ctx.out_dir
    with open(f"{out}/plausibility_sites{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["site_id", "name", "municipality", "verification_status", "cell_index", "in_study_area",
                    "eligible", "suitability_all_5", "suitability_without_redundancy", "data_type"])
        for r, c in zip(records, all_cells):
            ok = c >= 0
            w.writerow([r["site_id"], r["name"], r["municipality"], r["verification_status"], int(c), int(ok),
                        int(ok and c in set(eligible_base)),
                        f"{base[c]:.4f}" if ok else "", f"{values[c]:.4f}" if ok else "", data_type])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    titles = {"all_5_criteria": "all 5 criteria (redundancy lowers the sites by construction)",
              HEADLINE: "without station redundancy (headline)"}
    pool_titles = {"all_study_area": "all study-area cells", "eligible": "eligible cells"}
    for i, name in enumerate((HEADLINE, "all_5_criteria")):
        for j, pool_name in enumerate(pool_titles):
            null, obs, n = hist[(name, pool_name)]
            ax = axes[i, j]
            ax.hist(null, bins=50, color="#8aa6c1")
            ax.axvline(obs, color="#b5322a", lw=2, label=f"real sites (n={n}): {obs:.3f}")
            ax.set_title(f"{titles[name]}\nvs {pool_titles[pool_name]}", fontsize=9)
            ax.set_xlabel("mean suitability of the set")
            ax.set_ylabel(f"random sets (of {n_sets:,})")
            ax.legend(fontsize=8)
    fig.suptitle(f"Suitability of today's charger sites against random cells [{data_type}]", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}/plausibility_histogram{suffix}.png", dpi=140)
    plt.close(fig)

    summary = {
        "note": "Plausibility check, not validation: operators' choices are not ground truth. " + ctx.note,
        "data_type": data_type,
        "weights_source": method,
        "weights": {c: float(w) for c, w in zip(fuzzy_ahp.CRITERIA, weights)},
        "grid_cell_size_m": float(cell),
        "n_permutations": n_sets,
        "seed": args.seed,
        "p_value": "one-sided, (k + 1) / (N + 1)",
        "headline": HEADLINE,
        "sites": dict(
            total=len(records), in_study_area=int(inside.sum()), outside_study_area=int((~inside).sum()),
            names_outside_study_area=[r["name"] for r, ok in zip(records, inside) if not ok],
            distinct_cells=int(len(distinct)),
            confirmed_by_2_sources=int(confirmed.sum()),
            in_eligible_set=int(np.isin(sites, eligible_base).sum()),
            not_in_eligible_set=int((~np.isin(sites, eligible_base)).sum()),
            beyond_grid_proximity_proxy=int((~grid_ok[sites]).sum()),
            eligible_set_size=int(len(eligible_base))),
        "permutation_tests": results,
        "headline_robustness": robustness,
        "per_criterion_mean_against_random_sets": per_criterion,
        "poi_layer_check": poi_report,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(f"{out}/plausibility_summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("sites", "headline_robustness", "poi_layer_check")}, indent=1)[:6000])
    print(f"Wrote {out}/plausibility_summary{suffix}.json, plausibility_histogram{suffix}.png, "
          f"plausibility_sites{suffix}.csv")


if __name__ == "__main__":
    main()

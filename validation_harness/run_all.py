"""
run_all.py  (SYNTHETIC)
-----------------------
Runs the whole validation harness and writes the results to
validation_harness/results/<label>/.

    python validation_harness/run_all.py --label after

Pass criteria are the ones recorded in docs/decisions.md (2026-10-12):
  (a) NSGA-II reaches >= 95% of the exact front's hypervolume (10 seeds)
  (b) placements cluster or spread with the demand
  (c) the Bass fit recovers known p, q, m to within 10% (noise-free)
  (a2) full-size problem: run_robust's best coverage >= the greedy baseline's

Every number produced here comes from SYNTHETIC test scenarios.
"""

import argparse
import json
import subprocess
import time

from common import RESULTS_DIR, ROOT
import scenario_a_exact
import scenario_b_dispersion
import scenario_c_bass
import scenario_d_pipeline_scale
import unit_checks


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="results sub-folder, e.g. before / after")
    args = ap.parse_args()
    out_dir = RESULTS_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"VALIDATION HARNESS ({args.label}) -- *** SYNTHETIC test scenarios ***")
    print("=" * 70)
    t0 = time.time()
    timings = {}

    print("\nUnit checks")
    t = time.time()
    checks = unit_checks.run()
    timings["unit_checks"] = round(time.time() - t, 1)

    print("\nScenario (a): NSGA-II vs exact Pareto front")
    t = time.time()
    a = scenario_a_exact.run()
    scenario_a_exact.plot(a, out_dir / "scenario_a_exact_front.png")
    timings["scenario_a"] = round(time.time() - t, 1)

    print("\nScenario (b): clustered vs uniform demand")
    t = time.time()
    b, plot_data = scenario_b_dispersion.run()
    scenario_b_dispersion.plot(plot_data, out_dir / "scenario_b_placements.png")
    timings["scenario_b"] = round(time.time() - t, 1)

    print("\nScenario (c): Bass parameter recovery")
    t = time.time()
    c = scenario_c_bass.run()
    timings["scenario_c"] = round(time.time() - t, 1)

    print("\nScenario (a2): full-size synthetic problem vs the greedy baseline")
    t = time.time()
    d = scenario_d_pipeline_scale.run()
    timings["scenario_d"] = round(time.time() - t, 1)

    summary = {
        "data_type": "SYNTHETIC",
        "note": "Validation harness on SYNTHETIC test scenarios -- not Kathmandu Valley results.",
        "label": args.label,
        "code_commit": _git_commit(),
        "run_at_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "pass": {
            "a_single_run": a["pass"]["single_run"],
            "a_run_robust": a["pass"]["run_robust"],
            "a2_full_size_run_robust": d["pass"],
            "b_numeric": b["pass"],
            "c": c["pass"],
            "unit_checks": checks["pass"],
        },
        "runtime_seconds": timings,
        "unit_checks": checks,
        "scenario_a": a,
        "scenario_b": b,
        "scenario_c": c,
        "scenario_a2_full_size": d,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "-" * 70)
    ov = a["overall"]
    print(f"(a) single run : {ov['single_run']['hv_pct_of_exact_mean']:.1f}% of exact HV "
          f"(sd {ov['single_run']['hv_pct_of_exact_sd']:.1f}, worst instance "
          f"{ov['single_run']['worst_instance_mean']:.1f}%)  -> {'PASS' if a['pass']['single_run'] else 'FAIL'}")
    print(f"(a) run_robust : {ov['run_robust']['hv_pct_of_exact_mean']:.1f}% of exact HV "
          f"(sd {ov['run_robust']['hv_pct_of_exact_sd']:.1f}, worst instance "
          f"{ov['run_robust']['worst_instance_mean']:.1f}%)  -> {'PASS' if a['pass']['run_robust'] else 'FAIL'}")
    print(f"(a2) full size : run_robust best coverage {d['run_robust_best_coverage_min_over_seeds']:.2f}% vs greedy "
          f"{d['greedy']['coverage_pct']:.2f}%  -> {'PASS' if d['pass'] else 'FAIL'}")
    print(f"(b) clustered vs uniform (numeric part)  -> {'PASS' if b['pass'] else 'FAIL'}")
    print(f"(c) Bass recovery, noise-free            -> {'PASS' if c['pass'] else 'FAIL'}")
    print(f"unit checks                              -> {'PASS' if checks['pass'] else 'FAIL'}")
    print(f"\nWrote {out_dir}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

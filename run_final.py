"""
run_final.py
------------
One command for the final runs, to repeat whenever an expert's form arrives:

  1. scripts/aggregate_expert_ahp.py: all data/expert_ahp/*.json combined into
     data/compiled/expert_ahp_aggregate.json;
  2. the weight sets for the sensitivity check (data/compiled/weight_sets/);
  3. the final run with the expert weights into outputs/final_<cell>m/:
     Phases 1-3, 4, 5, 8 (today's chargers), 6 (selection frequency), and 7
     (seeds);
  4. the weight sensitivity: one front per weight set (run_pipeline.py and
     Phase 8) into outputs/final_<cell>m_weights_<set>/;
  5. scripts/weight_sensitivity_report.py: what the weight sets agree on.

Every step's output goes to logs/final/<step>.log. The run stops at the
first failure. Usage:
  python run_final.py                 everything (long: ask Avi first)
  python run_final.py --skip-seeds    everything but Phase 7
  python run_final.py --only sensitivity
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
import fuzzy_ahp  # noqa: E402

AGG = Path("data/compiled/expert_ahp_aggregate.json")
SETS = Path("data/compiled/weight_sets")
LOGS = Path("logs/final")


def write_weight_sets():
    """The sensitivity cases: (a) the experts, (b) equal, (c) the
    placeholders, (d) the experts without distance from existing chargers."""
    agg = json.loads(AGG.read_text(encoding="utf-8"))
    SETS.mkdir(parents=True, exist_ok=True)
    w = dict(agg["weights"])
    w["station_redundancy"] = 0.0
    total = sum(w.values())
    sets = {
        "expert": AGG,
        "equal": dict(label="REAL data, EQUAL weights 0.2 each (sensitivity)",
                      weights={c: 0.2 for c in fuzzy_ahp.CRITERIA}),
        "placeholder": dict(label="REAL data, PLACEHOLDER AHP weights (sensitivity)",
                            comparisons=[[a, b, *v] for (a, b), v in fuzzy_ahp.DEFAULT_COMPARISONS.items()]),
        "expert_without_E": dict(label=agg["label"].replace("EXPERT weights", "EXPERT weights without "
                                                            "distance-from-chargers") + " (sensitivity)",
                                 weights={c: v / total for c, v in w.items()}),
    }
    paths = {}
    for name, spec in sets.items():
        if isinstance(spec, Path):
            paths[name] = spec
            continue
        paths[name] = SETS / f"{name}.json"
        paths[name].write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return paths


def step(name, cmd):
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(cmd)}", flush=True)
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, *cmd], stdout=log, stderr=subprocess.STDOUT)
    with open(LOGS / "done.log", "a", encoding="utf-8") as done:
        done.write(f"{name} exit {code} {time.strftime('%Y-%m-%d %H:%M:%S')} ({time.time() - t0:.0f} s)\n")
    if code != 0:
        raise SystemExit(f"{name} failed (exit {code}); see {LOGS / (name + '.log')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cell-size", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--skip-seeds", action="store_true", help="leave out Phase 7")
    ap.add_argument("--only", choices=["final", "sensitivity"], default=None)
    args = ap.parse_args()

    step("aggregate", ["scripts/aggregate_expert_ahp.py"])
    paths = write_weight_sets()
    common = ["--data", "real", "--final", "--cell-size", str(args.cell_size)]
    final_dir = f"outputs/final_{args.cell_size}m"

    if args.only in (None, "final"):
        run = common + ["--weights", str(paths["expert"]), "--out-dir", final_dir]
        step("final_phase1-3", ["run_pipeline.py", *run])
        step("final_phase4", ["phase4_temporal.py", *run])
        step("final_phase5", ["phase5_validation.py", *run])
        step("final_phase8", ["phase8_plausibility.py", *run])
        step("final_phase6", ["phase6_selection_frequency.py", *run])
        if not args.skip_seeds:
            step("final_phase7", ["phase7_statistics.py", *run, "--seeds", str(args.seeds)])

    if args.only in (None, "sensitivity"):
        dirs = {"expert": final_dir}
        for name in ("equal", "placeholder", "expert_without_E"):
            dirs[name] = f"{final_dir}_weights_{name}"
            run = common + ["--weights", str(paths[name]), "--out-dir", dirs[name]]
            step(f"sens_{name}_phase1-3", ["run_pipeline.py", *run])
            step(f"sens_{name}_phase8", ["phase8_plausibility.py", *run])
        step("sensitivity_report", ["scripts/weight_sensitivity_report.py", "--cell-size", str(args.cell_size),
                                    *[f"{k}={v}" for k, v in dirs.items()]])
    print("done")


if __name__ == "__main__":
    main()

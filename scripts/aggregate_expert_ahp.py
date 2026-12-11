"""
aggregate_expert_ahp.py
-----------------------
Combine the experts' pairwise answers into the weights file the runners
read (python <runner> --weights data/compiled/expert_ahp_aggregate.json).

  1. every data/expert_ahp/*.json is one expert's answers (see E1.json);
     each answer becomes a triangular fuzzy number (k-1, k, k+1), with
     1 -> (1, 1, 1) and 9 -> (8, 9, 9);
  2. the consistency ratio of each expert's middle-value matrix is checked
     (Saaty; flagged above 0.10, but not dropped: that is Avi's call);
  3. the judgements are combined by their geometric mean, bound by bound;
  4. Buckley's method gives the weights of each expert and of the aggregate.

Writes data/compiled/expert_ahp_aggregate.json. Adding an expert = adding
a file and rerunning this script (run_final.py does both).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
import fuzzy_ahp  # noqa: E402

IN_DIR = Path("data/expert_ahp")
OUT = Path("data/compiled/expert_ahp_aggregate.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in-dir", default=str(IN_DIR))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    files = sorted(Path(args.in_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no expert files in {args.in_dir}")
    experts, per_expert = [], []
    for f in files:
        e = json.loads(f.read_text(encoding="utf-8"))
        comps = fuzzy_ahp.expert_comparisons(e["answers"], e["criteria_codes"])
        M = fuzzy_ahp.build_fuzzy_matrix(comparisons=comps)
        cr = fuzzy_ahp.consistency_ratio(M)
        experts.append(dict(id=e["expert"], role=e.get("role"), file=f.as_posix(),
                            consistency_ratio=round(cr["consistency_ratio"], 4), acceptable=cr["acceptable"],
                            buckley_weights={c: round(float(w), 4)
                                             for c, w in zip(fuzzy_ahp.CRITERIA, fuzzy_ahp.buckley_weights(M))}))
        per_expert.append(comps)
        flag = "" if cr["acceptable"] else f"  <-- above {fuzzy_ahp.CONSISTENCY_RATIO_LIMIT}"
        print(f"  {e['expert']}: CR {cr['consistency_ratio']:.3f}{flag}")

    agg = fuzzy_ahp.aggregate_comparisons(per_expert)
    M = fuzzy_ahp.build_fuzzy_matrix(comparisons=agg)
    weights = fuzzy_ahp.buckley_weights(M)
    ids = [e["id"] for e in experts]
    label = (f"REAL data, EXPERT weights ({ids[0]} only, n=1)" if len(ids) == 1
             else f"REAL data, EXPERT weights ({', '.join(ids)}; n={len(ids)})")
    out = {
        "label": label,
        "n_experts": len(ids),
        "aggregation": "geometric mean of the triangular fuzzy numbers, bound by bound; Buckley's method",
        "tfn_rule": "score k -> (k-1, k, k+1); 1 -> (1,1,1); 9 -> (8,9,9)",
        "experts": experts,
        "experts_above_cr_limit": [e["id"] for e in experts if not e["acceptable"]],
        "aggregate_consistency": fuzzy_ahp.consistency_ratio(M),
        "weights": {c: float(w) for c, w in zip(fuzzy_ahp.CRITERIA, weights)},
        "comparisons": [[a, b, *v] for (a, b), v in agg.items()],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  {label}: " + ", ".join(f"{c} {w:.3f}" for c, w in out["weights"].items()))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

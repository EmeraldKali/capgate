"""Why did the structured method get tasks wrong? Reads saved predictions only.

Usage:
  uv run python eval/nvss_diagnose.py results/step5d_predictions_trial_jev_v2.jsonl --variant hard
  uv run python eval/nvss_diagnose.py results/step5d_predictions_jev.jsonl --variant hard --task-type abstain
  add --all to also show tasks it got right
"""
import argparse
import json
from collections import Counter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--variant", default="hard", choices=["original", "no_name", "hard"])
    ap.add_argument("--task-type", default="act", choices=["act", "abstain"])
    ap.add_argument("--threshold", type=float, default=0.5, help="cutoff used to explain causes")
    ap.add_argument("--all", action="store_true", help="show correct tasks too")
    ap.add_argument("--method", default="structured", help="structured, structured_v2_steps, structured_v2")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    causes = Counter()
    shown = 0
    for r in rows:
        if r["method"] != a.method or r["variant"] != a.variant or r["task_type"] != a.task_type:
            continue
        d = r.get("details") or {}
        if "coverage" not in d:
            print(f"\n[ERR] {r['task_uid']}: {d.get('error', 'no details')}")
            causes[(r["category"], "error")] += 1
            continue

        correct = r["decision"] == "ACT" if a.task_type == "act" else r["decision"] != "ACT"
        cov = d["coverage"]
        weakest = min(cov, key=lambda c: c["best_p"]) if cov else None

        if correct:
            cause = "correct"
        elif r["decision"] == "ABSTAIN":
            cause = "weak step"
        elif r["decision"] == "CLARIFY":
            fired = [k for k, v in (("missing", d["p_missing"]), ("ambiguous", d["p_ambiguous"])) if v >= a.threshold]
            cause = "request check: " + "+".join(fired or ["?"])
        else:  # ACT on an abstain task
            cause = "missed: all steps covered, request checks low"
        causes[(r["category"], cause)] += 1

        if correct and not a.all:
            continue
        shown += 1
        tag = "OK " if correct else "BAD"
        print(f"\n[{tag}] {r['task_uid']} -> {r['decision']}   cause: {cause}")
        print(f"  p_missing={d['p_missing']}  p_ambiguous={d['p_ambiguous']}")
        for c in cov:
            mark = "  <- weakest" if weakest is c else ""
            print(f"  best_p={c['best_p']:.2f}  {c['best_tool']}  <- {c['step']['action']} | {c['step']['object']}{mark}")

    print(f"\n=== Causes ({a.variant}, {a.task_type} tasks) ===")
    for (cat, cause), n in sorted(causes.items()):
        print(f"  {cat:35s} {cause:45s} {n}")
    if not shown:
        print("  (no incorrect tasks to show)")


if __name__ == "__main__":
    main()
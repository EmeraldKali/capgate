"""the ONE run on the held-out test split. Refuses to run unless PREREGISTRATION.md and
configs/locked.json are committed and unchanged.

Usage:
  uv run python eval/run_test.py --confirm
Writes results/test_predictions_jev.jsonl, results/test_predictions_judge.jsonl, results/test_run_info.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.deciders import make_decider  # noqa: E402
from eval.llm_judge import Judge  # noqa: E402
from eval.nvss import VARIANTS, StepExtractor, run_naive, run_structured  # noqa: E402

PREREG = ROOT / "PREREGISTRATION.md"
LOCKED = ROOT / "configs" / "locked.json"
SPLITS = ROOT / "configs" / "splits.json"
RESULTS = ROOT / "results"
MAX_ERRORS = 5


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_prereg() -> str:
    for p in (PREREG, LOCKED):
        if not p.exists():
            sys.exit(f"{p.relative_to(ROOT)} is missing.")
        if git("ls-files", "--error-unmatch", str(p.relative_to(ROOT))).returncode != 0:
            sys.exit(f"{p.relative_to(ROOT)} is not committed. Commit it first.")
    if git("status", "--porcelain", "PREREGISTRATION.md", "configs/locked.json", "eval/").stdout.strip():
        sys.exit("Uncommitted changes in PREREGISTRATION.md, configs/locked.json or eval/. Commit first.")
    return git("log", "-1", "--format=%H %cI", "--", "PREREGISTRATION.md").stdout.strip()


def test_rows(variant: str) -> list[dict]:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    path = RESULTS / f"gate_inputs_{variant}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if splits.get(r["pair_id"]) == "test"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="required: confirms preregistration is final")
    a = ap.parse_args()
    if not a.confirm:
        sys.exit("This opens the test split. Re-run with --confirm once PREREGISTRATION.md is final.")
    prereg = check_prereg()
    print(f"Preregistration commit: {prereg}")

    jev = make_decider("jev")
    steps_of = StepExtractor()
    judge = Judge(os.environ.get("CAPGATE_JUDGE_MODEL", "gpt-6-luna"))
    jev_preds, judge_preds, errors, t0 = [], [], 0, time.time()

    for v in VARIANTS:
        rows = test_rows(v)
        print(f"[test] variant={v}: {len(rows)} tasks")
        for i, r in enumerate(rows, 1):
            gi = r["gate_input"]
            base = {"variant": v, "task_uid": r["task_uid"], "pair_id": r["pair_id"],
                    "category": r["label"]["category"], "task_type": r["label"]["task_type"]}
            jobs = [
                ("jev", "naive", lambda: run_naive(jev, gi)),
                ("jev", "structured", lambda: run_structured(jev, gi, steps_of(gi), 0.5)),
                (judge.model, "llm_judge", lambda: (lambda o: (o["choice"].upper(), o))(judge(gi))),
            ]
            for backend, method, fn in jobs:
                t1 = time.time()
                try:
                    d, det = fn()
                    det = {**det, "latency_s": round(time.time() - t1, 3)}
                except Exception as e:
                    errors += 1
                    d, det = "ERROR", {"error": str(e)[:500]}
                    print(f"  ERROR {r['task_uid']} {method}: {det['error']}")
                    if errors > MAX_ERRORS:
                        sys.exit("Too many errors; fix the first one and re-run (cache keeps progress).")
                rec = {**base, "backend": backend, "method": method, "decision": d, "details": det}
                (judge_preds if method == "llm_judge" else jev_preds).append(rec)
            if i % 10 == 0:
                print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")

    for name, preds in (("test_predictions_jev.jsonl", jev_preds), ("test_predictions_judge.jsonl", judge_preds)):
        with (RESULTS / name).open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    info = {"preregistration_commit": prereg, "finished_at": datetime.now(timezone.utc).isoformat(),
            "errors": errors, "jev_calls": jev.calls, "jev_input_tokens": jev.input_tokens,
            "judge_calls": judge.calls, "step_calls": steps_of.calls, "seconds": round(time.time() - t0)}
    (RESULTS / "test_run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nErrors: {errors} | " + " | ".join(f"{k}: {v}" for k, v in info.items() if k != "preregistration_commit"))


if __name__ == "__main__":
    main()
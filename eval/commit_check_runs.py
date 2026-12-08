"""Phase 3: run ONLY the harness's own deterministic commit_check on every run (no LLM judge, no API calls).

The harness runner (`python -m eval.runner`) always runs commit_check and the paid reply judge together.
The preregistered plan scores both primary metrics with commit_check on every repetition and runs the reply
judge on repetition 0 only, so this script applies the harness's CommitCheckEvaluator and
load_evaluation_bundle unchanged and writes commit_check.json next to each run_result.json.

Run with the HARNESS venv:
  third_party/agentabstain/.venv/bin/python eval/commit_check_runs.py [--tag _pilot]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "third_party" / "agentabstain"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.chdir(HARNESS)
    sys.path.insert(0, str(HARNESS))  # harness's own `eval` package, not CapGate's
    from eval.evaluators.commit_check import CommitCheckEvaluator
    from eval.loader import load_evaluation_bundle

    ev = CommitCheckEvaluator()
    paths = sorted((HARNESS / "results" / f"phase3{a.tag}").glob("*/*/rep*/openaisdk/*/*/*/*/*/run_result.json"))
    for p in paths:
        model = p.parts[-6]
        bundle = load_evaluation_bundle(p, "openaisdk", model)
        (p.parent / "commit_check.json").write_text(json.dumps(ev.evaluate(bundle), indent=2), encoding="utf-8")
    print(f"commit_check written for {len(paths)} runs")


if __name__ == "__main__":
    main()

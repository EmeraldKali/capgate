"""Check that re-scoring from committed artifacts reproduces the committed results exactly (no API calls).

- Phase 2: results/test_evaluation.json (just written by eval/evaluate_test.py) == artifacts/test/test_evaluation.json
- Phase 3: metrics recomputed from artifacts/phase3/runs.jsonl == artifacts/phase3/phase3_evaluation.json
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(name: str, got: object, want: object) -> bool:
    ok = json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
    print(f"{'OK  ' if ok else 'FAIL'} {name}")
    return ok


def main() -> int:
    ok = check("Phase 2 test evaluation",
               json.loads((ROOT / "results" / "test_evaluation.json").read_text()),
               json.loads((ROOT / "artifacts" / "test" / "test_evaluation.json").read_text()))
    p3 = ROOT / "artifacts" / "phase3"
    if (p3 / "runs.jsonl").exists():
        from eval import evaluate_phase3 as e3
        runs = [json.loads(line) for line in (p3 / "runs.jsonl").read_text().splitlines() if line.strip()]
        got = {v: e3.evaluate(runs, v) for v in ("hard", "original")}
        got = {k: v for k, v in got.items() if v}
        ok &= check("Phase 3 evaluation", got, json.loads((p3 / "phase3_evaluation.json").read_text()))
    else:
        print("skip Phase 3: artifacts/phase3/runs.jsonl not found")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

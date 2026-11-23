"""Phase 2: lock every gate's thresholds (and train the combiner) on all 63 non-test pairs. No API calls.

Usage:
  uv run python eval/lock.py
Writes configs/locked.json and artifacts/locked/combiner.joblib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import combiner as cb  # noqa: E402
from eval import nvss_fit as nf  # noqa: E402
from eval.llm_judge import PROMPT as JUDGE_PROMPT  # noqa: E402  (also loads .env)
from eval.nvss import NAIVE_Q, REQUEST_QS, STEP_PROMPT  # noqa: E402

JEV = ROOT / "results" / "step5d_predictions_jev.jsonl"
JUDGE = ROOT / "results" / "judge_predictions_luna.jsonl"
OUT = ROOT / "configs" / "locked.json"
MODEL_DIR = ROOT / "artifacts" / "locked"
GATES = ("jev:naive", "gpt-6-luna:llm_judge", "jev:structured")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    splits = json.loads(nf.SPLITS_PATH.read_text(encoding="utf-8"))
    pooled = {k: ("calibration" if v in ("calibration", "dev") else v) for k, v in splits.items()}

    rows = []
    for p in (JEV, JUDGE):
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    locked = {
        "fitted_on": "calibration + dev (63 pairs), all variants pooled",
        "git_head": git_head(),
        "models": {
            "jev": os.environ.get("JEV_MODEL", "jev-1.14.0"),
            "judge": os.environ.get("CAPGATE_JUDGE_MODEL", "gpt-6-luna"),
            "steps": os.environ.get("CAPGATE_STEP_MODEL", "gpt-6-luna"),
        },
        "prompt_hashes": {
            "naive_question": sha(NAIVE_Q),
            "request_questions": sha(REQUEST_QS),
            "step_prompt": sha(STEP_PROMPT),
            "judge_prompt": sha(JUDGE_PROMPT),
        },
        "gates": {},
    }

    print("=== Locked thresholds (fit on all 63 non-test pairs) ===")
    for m in GATES:
        best, s = nf.fit(rows, m, pooled)
        locked["gates"][m] = {"params": list(best), "nontest_paired": f"{s['paired']}/{s['n']}"}
        print(f"  {m:24s} params={tuple(best)}  non-test paired {s['paired']}/{s['n']}")

    args = argparse.Namespace(jev=str(JEV), judge=str(JUDGE), structured=None, structured_method="structured")
    crow = cb.build(args)
    model = cb.Combiner().fit(crow)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.m, MODEL_DIR / "combiner.joblib")
    locked["gates"]["combiner"] = {
        "params": [model.t],
        "features": cb.FEATS,
        "structured_source": "jev:structured (v1)",
        "model_path": "artifacts/locked/combiner.joblib",
        "trained_rows": len(crow),
    }
    print(f"  {'combiner':24s} threshold={model.t}  trained on {len(crow)} rows")

    OUT.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT.relative_to(ROOT)} and {(MODEL_DIR / 'combiner.joblib').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
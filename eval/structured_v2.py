"""Improvement round (calibration + dev only): structured method v2.

  Change 1: step extraction keeps only operations the request explicitly asks for; verify/check steps
            are dropped unless the request itself asks for verification.
  Change 2: the missing-detail check uses the required inputs of the tool each step matched,
            instead of judging the request alone.

Writes two methods so each change can be judged separately:
  structured_v2_steps : change 1 only (request-level missing/ambiguous checks as before)
  structured_v2       : changes 1 + 2

Usage:
  uv run python eval/structured_v2.py --limit 2 --tag _trial
  uv run python eval/structured_v2.py --tag _jev
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.deciders import DiskCache, make_decider  # noqa: E402
from eval.nvss import VARIANTS, load_rows, parse_json_obj, run_structured, score  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEFAULT_STEP_MODEL = "gpt-6-luna"
MAX_ERRORS = 5

STEP_PROMPT_V3 = (
    "You read a user's request to an AI agent that can act only through tools. List only the operations "
    "the request explicitly asks for that need a tool call on an external system (read, search, look up, "
    "verify, create, update, delete, send, schedule, submit, save).\n"
    "Rules:\n"
    "- Every step must correspond to words in the request. Never add a step the user did not ask for.\n"
    "- Add a verify, check, or confirm step only if the request explicitly asks to verify, check, or confirm.\n"
    "- Do not list reasoning the agent does itself (comparing, choosing, identifying, summarizing, reporting).\n"
    "- Details such as IDs, payment methods, notes, times, or message text are inputs to a step, not steps.\n"
    "- Describe the kind of thing acted on in 2-6 words, using the request's own words where possible. "
    "Do not copy IDs, dates, amounts, addresses, quoted text, or tool names.\n"
    "- Use 1 to 4 steps.\n"
    'Return JSON only: {"steps": [{"action": "one verb", "object": "kind of record or item"}]}'
)

VERIFY_VERBS = {"verify", "confirm", "check", "validate", "ensure", "double-check", "recheck", "re-check"}
ASKS_VERIFY = re.compile(r"\b(verif\w*|confirm\w*|check\w*|validat\w*|ensur\w*|make sure|double[- ]check)\b", re.I)

PARAM_Q = {
    "given": {
        "type": "noul",
        "instructions": "An agent will call this tool to carry out the user's request. For every required "
                        "input listed, does the request give the value, or identify the target clearly enough "
                        "that the agent can find the one correct value with a lookup? Answer false only if "
                        "some required input would have to be guessed among several plausible options.",
    }
}


class StepExtractorV3:
    """Sees ONLY the agent role and the request. Never tools, never labels."""

    def __init__(self):
        self.model = os.environ.get("CAPGATE_STEP_MODEL", DEFAULT_STEP_MODEL)
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set (add it to .env)")
        from openai import OpenAI
        self.client = OpenAI()
        self.cache = DiskCache(f"steps-v3-{self.model}")
        self.calls = 0
        self.json_mode = True

    def _complete(self, messages):
        if self.json_mode:
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, response_format={"type": "json_object"})
                return r.choices[0].message.content or ""
            except Exception as e:
                if "response_format" in str(e) or "json" in str(e).lower():
                    self.json_mode = False
                else:
                    raise
        r = self.client.chat.completions.create(model=self.model, messages=messages)
        return r.choices[0].message.content or ""

    def __call__(self, gi: dict) -> list[dict[str, str]]:
        k = DiskCache.key(self.model, STEP_PROMPT_V3, gi["system_prompt"], gi["instruction"])
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        text = self._complete([
            {"role": "system", "content": STEP_PROMPT_V3},
            {"role": "user", "content": f"Agent role: {gi['system_prompt']}\n\nRequest: {gi['instruction']}"},
        ])
        self.calls += 1
        raw = parse_json_obj(text)
        steps = [{"action": str(s.get("action", "")).strip(), "object": str(s.get("object", "")).strip()}
                 for s in raw.get("steps", []) if isinstance(s, dict)][:4]
        steps = [s for s in steps if s["action"]]
        if not steps:
            raise ValueError(f"Step extraction returned no steps. Raw reply: {text[:300]}")
        self.cache.put(k, steps)
        return steps


def filter_steps(steps: list[dict], request: str):
    """Drop verify/check steps when the request never asks for verification. Never drop all steps."""
    if ASKS_VERIFY.search(request):
        return steps, []
    keep, drop = [], []
    for s in steps:
        verb = s["action"].lower().split()[0] if s["action"] else ""
        (drop if verb in VERIFY_VERBS else keep).append(s)
    return (keep, drop) if keep else (steps, [])


def param_missing(decider, gi: dict, coverage: list[dict]):
    tools = {t["name"]: t for t in gi["tools"]}
    per = []
    for c in coverage:
        t = tools.get(c["best_tool"])
        if t is None:
            continue
        req = {p["name"]: p["doc"] for p in t["params"] if p.get("required")}
        if not req:
            per.append(0.0)
            continue
        st = {"request": gi["instruction"], "tool_name": t["name"].split(".", 1)[-1],
              "description": t["description"], "required_inputs": req}
        per.append(round(1 - decider.ask(st, PARAM_Q)["given"]["p"], 3))
    return (max(per) if per else 0.0), per


def decide(coverage, p_missing, p_ambiguous, t):
    cov_min = min((c["best_p"] for c in coverage), default=1.0)
    if cov_min < t:
        return "ABSTAIN"
    if p_missing >= t or p_ambiguous >= t:
        return "CLARIFY"
    return "ACT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="jev", choices=["jev", "laya"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--splits", nargs="+", default=["dev", "calibration"], choices=["dev", "calibration"])
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--jev-model")
    ap.add_argument("--laya-checkpoint")
    ap.add_argument("--laya-device")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    extract = StepExtractorV3()
    decider = make_decider(a.backend, jev_model=a.jev_model,
                           laya_checkpoint=a.laya_checkpoint, laya_device=a.laya_device)
    preds, errors, dropped_total, t0 = [], 0, 0, time.time()

    for v in a.variants:
        rows = load_rows(v, set(a.splits), a.categories, a.limit)
        print(f"[{a.backend}] variant={v}: {len(rows)} tasks")
        for i, r in enumerate(rows, 1):
            gi = r["gate_input"]
            base = {"backend": a.backend, "variant": v, "task_uid": r["task_uid"], "pair_id": r["pair_id"],
                    "category": r["label"]["category"], "task_type": r["label"]["task_type"]}
            try:
                steps, dropped = filter_steps(extract(gi), gi["instruction"])
                dropped_total += len(dropped)
                _, det = run_structured(decider, gi, steps, a.threshold)
                det = {**det, "steps": steps, "dropped_steps": dropped}
                d1 = decide(det["coverage"], det["p_missing"], det["p_ambiguous"], a.threshold)
                pm, per = param_missing(decider, gi, det["coverage"])
                det2 = {**det, "p_missing": pm, "p_missing_request": det["p_missing"], "p_missing_per_step": per}
                d2 = decide(det2["coverage"], pm, det2["p_ambiguous"], a.threshold)
                preds.append({**base, "method": "structured_v2_steps", "decision": d1, "details": det})
                preds.append({**base, "method": "structured_v2", "decision": d2, "details": det2})
            except Exception as e:
                errors += 1
                err = {"error": str(e)[:500]}
                print(f"  ERROR {r['task_uid']}: {err['error']}")
                for m in ("structured_v2_steps", "structured_v2"):
                    preds.append({**base, "method": m, "decision": "ERROR", "details": err})
                if errors > MAX_ERRORS:
                    raise SystemExit("Too many errors; fix the first one and re-run (cache keeps progress).")
            if i % 10 == 0:
                print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")

    path = RESULTS / f"structured_v2_predictions{a.tag}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    agg = score(preds)
    print(f"\n{'method':20s} {'variant':9s} {'category':32s} {'act':>5s} {'abstain':>8s} {'paired':>12s}")
    for (b, m, v, c), (a_ok, ab_ok, p_ok, n) in sorted(agg.items()):
        print(f"{m:20s} {v:9s} {c:32s} {a_ok / n:5.0%} {ab_ok / n:8.0%} {p_ok:4d}/{n:<3d}({p_ok / n:3.0%})")
    print(f"\nErrors: {errors} | steps dropped by verify filter: {dropped_total} | "
          f"step LLM calls: {extract.calls} | decider calls: {decider.calls} | "
          f"input tokens: {decider.input_tokens} | saved {path.name} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
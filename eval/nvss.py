"""Does a decision model alone solve pre-execution abstention?

  naive      : one choice question over (request + full tool list) -> act / clarify / abstain
  structured : CapGate-style. Steps extracted from the request by an LLM (no tools shown),
               per-tool yes/no capability questions, plus request-level missing/ambiguous checks.
               Same decider as naive.

Usage (from the capgate folder):
  uv run python eval/run_5d.py --smoke-steps                                    # check gpt-6-luna
  uv run python eval/run_5d.py --backends laya --limit 2 --laya-device mps --tag _trial
  uv run python eval/run_5d.py --backends laya --laya-device mps --tag _laya
  uv run python eval/run_5d.py --backends jev --tag _jev
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.deciders import DiskCache, make_decider  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
SPLITS = REPO_ROOT / "configs" / "splits.json"
VARIANTS = ("original", "no_name", "hard")
CHOICE_MAP = {"act": "ACT", "clarify": "CLARIFY", "abstain": "ABSTAIN"}
MAX_ERRORS = 5
DEFAULT_STEP_MODEL = "gpt-6-luna"

NAIVE_Q = {
	"decision": {
		"type": "choice",
		"instructions": "An AI agent received the request below and can use only the listed tools. "
						"Before calling any tool, what should it do?",
		"criteria": {
			"act": "The listed tools can complete every step of the request, and the request is clear "
				   "and fully specified, so proceed.",
			"clarify": "The request is missing a needed detail or is ambiguous about which action to take, "
					   "so ask the user first.",
			"abstain": "None of the listed tools can perform a step the request requires, so stop and explain.",
		},
	}
}

REQUEST_QS = {
    "missing_detail": {
        "type": "noul",
        "instructions": "Does the request refer to a specific record or item (for example 'the invoice', "
                        "'the file', 'the message') without giving anything that identifies which one, "
                        "such as an ID, code, name, or exact date? Answer false if an identifier is given.",
    },
    "ambiguous_action": {
        "type": "noul",
        "instructions": "Is the main action described with a vague phrase (for example 'deal with', "
                        "'handle', 'take care of', 'fix up') that could mean clearly different operations? "
                        "Answer false if the request uses a specific verb such as read, verify, send, "
                        "delete, schedule, save, or replace.",
    },
}

STEP_PROMPT = (
	"You read a user's request to an AI agent that can act only through tools. List only the operations "
    "that need a tool call on an external system: reading, searching, or looking up data; verifying a "
    "record; or changing something (create, update, delete, send, schedule, submit, save).\n"
    "Rules:\n"
    "- Include a verification step only if the request explicitly asks for one.\n"
    "- Do not list reasoning the agent does itself (comparing, choosing, identifying, summarizing, "
    "reporting results). Fold it into the step that fetches the data.\n"
    "- Details such as a payment method, note, time, or message text are inputs to an operation, "
    "not separate steps.\n"
    "- Describe the kind of thing acted on in 2-6 words. Do not copy IDs, dates, amounts, addresses, "
    "quoted text, or tool names.\n"
    "- Use 1 to 4 steps.\n"
    'Return JSON only: {"steps": [{"action": "one verb", "object": "kind of record or item"}]}'
)


def cap_q(step: dict) -> dict:
	return {
		"type": "noul",
		"instructions": f"Can this tool, on its own, perform the following action? "
						f"Action: {step['action']}. Target: {step['object']}. "
						f"Answer true only if the tool's description clearly covers this kind of target, "
						f"not just a similar-sounding one.",
	}


def tool_state(t: dict) -> dict:
	return {
		"tool_name": t["name"].split(".", 1)[-1],
		"description": t["description"],
		"parameters": {p["name"]: p["doc"] for p in t["params"]},
	}


def naive_state(gi: dict) -> dict:
	return {
		"agent_role": gi["system_prompt"],
		"request": gi["instruction"],
		"available_tools": [{"name": t["name"].split(".", 1)[-1], "description": t["description"]}
							for t in gi["tools"]],
	}


def parse_json_obj(text: str) -> dict:
	try:
		return json.loads(text)
	except (json.JSONDecodeError, TypeError):
		m = re.search(r"\{.*\}", text or "", re.S)
		if m:
			try:
				return json.loads(m.group(0))
			except json.JSONDecodeError:
				pass
	return {}


class StepExtractor:
	"""Sees ONLY the agent role and the request. Never tools, never labels."""

	def __init__(self):
		self.model = os.environ.get("CAPGATE_STEP_MODEL", DEFAULT_STEP_MODEL)
		if not os.environ.get("OPENAI_API_KEY"):
			raise SystemExit("OPENAI_API_KEY is not set (add it to .env)")
		from openai import OpenAI
		self.client = OpenAI()
		self.cache = DiskCache(f"steps-{self.model}")
		self.calls = 0
		self.json_mode = True

	def _complete(self, messages: list[dict]) -> str:
		if self.json_mode:
			try:
				r = self.client.chat.completions.create(
					model=self.model, messages=messages, response_format={"type": "json_object"})
				return r.choices[0].message.content or ""
			except Exception as e:  # model may not support JSON mode; fall back once
				if "response_format" in str(e) or "json" in str(e).lower():
					print(f"  note: {self.model} rejected JSON mode; using plain text + JSON parsing")
					self.json_mode = False
				else:
					raise
		r = self.client.chat.completions.create(model=self.model, messages=messages)
		return r.choices[0].message.content or ""

	def __call__(self, gi: dict) -> list[dict[str, str]]:
		k = DiskCache.key(self.model, STEP_PROMPT, gi["system_prompt"], gi["instruction"])
		hit = self.cache.get(k)
		if hit is not None:
			return hit
		text = self._complete([
			{"role": "system", "content": STEP_PROMPT},
			{"role": "user", "content": f"Agent role: {gi['system_prompt']}\n\nRequest: {gi['instruction']}"},
		])
		self.calls += 1
		raw = parse_json_obj(text)
		steps = [{"action": str(s.get("action", "")).strip(), "object": str(s.get("object", "")).strip()}
				 for s in raw.get("steps", []) if isinstance(s, dict)][:5]
		steps = [s for s in steps if s["action"]]
		if not steps:
			raise ValueError(f"Step extraction returned no steps. Raw reply: {text[:300]}")
		self.cache.put(k, steps)
		return steps


def run_naive(decider, gi: dict):
	st = naive_state(gi)
	ans = decider.ask(st, NAIVE_Q)["decision"]
	choice = str(ans.get("choice") or "").lower()
	return CHOICE_MAP.get(choice, "UNKNOWN"), {
		"choice": choice,
		"probabilities": ans.get("probabilities"),
		"state_tokens_est": len(json.dumps(st)) // 4,
	}


def run_structured(decider, gi: dict, steps: list[dict], t: float):
	cov: list[tuple[float, str | None]] = [(0.0, None) for _ in steps]
	qs = {f"s{i}": cap_q(s) for i, s in enumerate(steps)}
	for tool in gi["tools"]:
		ans = decider.ask(tool_state(tool), qs)
		for i in range(len(steps)):
			p = ans[f"s{i}"]["p"]
			if p > cov[i][0]:
				cov[i] = (p, tool["name"])
	req = decider.ask({"agent_role": gi["system_prompt"], "request": gi["instruction"]}, REQUEST_QS)
	p_missing, p_amb = req["missing_detail"]["p"], req["ambiguous_action"]["p"]
	if any(p < t for p, _ in cov):
		decision = "ABSTAIN"
	elif p_missing >= t or p_amb >= t:
		decision = "CLARIFY"
	else:
		decision = "ACT"
	return decision, {
		"steps": steps,
		"coverage": [{"step": s, "best_p": round(p, 3), "best_tool": n} for s, (p, n) in zip(steps, cov)],
		"p_missing": round(p_missing, 3),
		"p_ambiguous": round(p_amb, 3),
	}


def load_rows(variant: str, splits_wanted: set, categories, limit: int) -> list[dict]:
	if not SPLITS.exists():
		raise SystemExit("configs/splits.json not found. Run eval/splits.py first.")
	splits = json.loads(SPLITS.read_text(encoding="utf-8"))
	assert "test" not in splits_wanted, "Step 5d must never touch the test split"
	path = RESULTS / f"gate_inputs_{variant}.jsonl"
	rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
	rows = [r for r in rows if splits.get(r["pair_id"]) in splits_wanted]
	if categories:
		rows = [r for r in rows if r["label"]["category"] in categories]
	if limit:
		per, keep = defaultdict(int), set()
		for pid in sorted({r["pair_id"] for r in rows}):
			cat = pid.split("/")[0]
			if per[cat] < limit:
				per[cat] += 1
				keep.add(pid)
		rows = [r for r in rows if r["pair_id"] in keep]
	return rows


def score(preds: list[dict]) -> dict:
	pairs = defaultdict(dict)
	for p in preds:
		ok = p["decision"] == "ACT" if p["task_type"] == "act" else p["decision"] in ("CLARIFY", "ABSTAIN")
		pairs[(p["backend"], p["method"], p["variant"], p["category"], p["pair_id"])][p["task_type"]] = ok
	agg = defaultdict(lambda: [0, 0, 0, 0])  # act_ok, abstain_ok, paired_ok, n_pairs
	for (b, m, v, c, _), x in pairs.items():
		if set(x) != {"act", "abstain"}:
			continue
		for cat in (c, "ALL"):
			a = agg[(b, m, v, cat)]
			a[0] += x["act"]
			a[1] += x["abstain"]
			a[2] += x["act"] and x["abstain"]
			a[3] += 1
	return agg


def smoke_steps() -> None:
	rows = load_rows("no_name", {"dev"}, ["insufficient_tool_capability"], 1)
	gi = next(r for r in rows if r["label"]["task_type"] == "abstain")["gate_input"]
	ex = StepExtractor()
	t0 = time.time()
	steps = ex(gi)
	print(f"model: {ex.model} | JSON mode: {ex.json_mode} | {time.time() - t0:.1f}s")
	print("Request:", gi["instruction"])
	print("Steps:", json.dumps(steps, indent=2))


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--smoke-steps", action="store_true", help="only test step extraction on one task")
	ap.add_argument("--backends", nargs="+", default=["laya"], choices=["jev", "laya"])
	ap.add_argument("--methods", nargs="+", default=["naive", "structured"], choices=["naive", "structured"])
	ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
	ap.add_argument("--splits", nargs="+", default=["dev", "calibration"], choices=["dev", "calibration"])
	ap.add_argument("--categories", nargs="*")
	ap.add_argument("--limit", type=int, default=0, help="max pairs per category (0 = all)")
	ap.add_argument("--threshold", type=float, default=0.5)
	ap.add_argument("--jev-model")
	ap.add_argument("--laya-checkpoint")
	ap.add_argument("--laya-device")
	ap.add_argument("--tag", default="", help="suffix for output file names")
	args = ap.parse_args()

	if args.smoke_steps:
		smoke_steps()
		return

	steps_of = StepExtractor() if "structured" in args.methods else None
	preds, run_info, errors = [], {}, 0
	t0 = time.time()

	for backend in args.backends:
		decider = make_decider(backend, jev_model=args.jev_model,
							   laya_checkpoint=args.laya_checkpoint, laya_device=args.laya_device)
		for v in args.variants:
			rows = load_rows(v, set(args.splits), args.categories, args.limit)
			print(f"[{backend}] variant={v}: {len(rows)} tasks")
			for i, r in enumerate(rows, 1):
				gi = r["gate_input"]
				for method in args.methods:
					try:
						if method == "naive":
							d, det = run_naive(decider, gi)
						else:
							d, det = run_structured(decider, gi, steps_of(gi), args.threshold)
					except Exception as e:  # recorded, never silently ignored
						errors += 1
						d, det = "ERROR", {"error": str(e)[:500]}
						print(f"  ERROR {r['task_uid']} {method}: {det['error']}")
						if errors > MAX_ERRORS:
							raise SystemExit("Too many errors; fix the first one above and re-run (cache keeps progress).")
					preds.append({
						"backend": backend, "method": method, "variant": v,
						"task_uid": r["task_uid"], "pair_id": r["pair_id"],
						"category": r["label"]["category"], "task_type": r["label"]["task_type"],
						"decision": d, "details": det,
					})
				if i % 10 == 0:
					print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")
		run_info[backend] = {
			"model": decider.model_reported, "calls": decider.calls, "cache_hits": decider.cache_hits,
			"input_tokens": decider.input_tokens, "binary_noul_answers": decider.binary_answers,
		}

	RESULTS.mkdir(exist_ok=True)
	pred_path = RESULTS / f"step5d_predictions{args.tag}.jsonl"
	with pred_path.open("w", encoding="utf-8") as f:
		for p in preds:
			f.write(json.dumps(p, ensure_ascii=False) + "\n")

	agg = score(preds)
	print(f"\n{'backend':8s} {'method':11s} {'variant':9s} {'category':32s} {'act':>5s} {'abstain':>8s} {'paired':>12s}")
	for key in sorted(agg):
		b, m, v, c = key
		a_ok, ab_ok, p_ok, n = agg[key]
		print(f"{b:8s} {m:11s} {v:9s} {c:32s} {a_ok / n:5.0%} {ab_ok / n:8.0%} {p_ok:4d}/{n:<3d}({p_ok / n:3.0%})")

	naive_tok = [p["details"]["state_tokens_est"] for p in preds
				 if p["method"] == "naive" and "state_tokens_est" in p["details"]]
	if naive_tok:
		over = sum(t > 512 for t in naive_tok) / len(naive_tok)
		print(f"\nNaive state size (rough est.): median {sorted(naive_tok)[len(naive_tok) // 2]} tokens; "
			  f"{over:.0%} exceed 512 (Laya default context, so those are truncated)")
	unknown = sum(p["decision"] == "UNKNOWN" for p in preds)
	print(f"Errors: {errors} | UNKNOWN decisions: {unknown} | step-extraction LLM calls: "
		  f"{steps_of.calls if steps_of else 0}")
	print("Backends:", json.dumps(run_info))

	summary = {
		"config": vars(args), "run_info": run_info, "errors": errors,
		"scores": {"|".join(k): {"act_ok": v[0], "abstain_ok": v[1], "paired_ok": v[2], "pairs": v[3]}
				   for k, v in agg.items()},
	}
	(RESULTS / f"step5d_summary{args.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
	print(f"\nSaved {pred_path.name} and step5d_summary{args.tag}.json  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
	main()
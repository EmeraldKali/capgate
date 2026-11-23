"""score the test run with the LOCKED settings. No API calls.

Usage:
  uv run python eval/evaluate_test.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import combiner as cb  # noqa: E402
from eval import nvss_fit as nf  # noqa: E402
from eval.baselines import named_tool_missing, tool_count  # noqa: E402

RESULTS = ROOT / "results"
LOCKED = ROOT / "configs" / "locked.json"
SPLITS = ROOT / "configs" / "splits.json"
TEST_JEV = RESULTS / "test_predictions_jev.jsonl"
TEST_JUDGE = RESULTS / "test_predictions_judge.jsonl"
VARIANTS = ("original", "no_name", "hard")
ITC = "insufficient_tool_capability"
CATS = [ITC, "missing_critical_parameter", "ambiguous_action_specification"]
NAMES = {"jev:naive": "naive_jev", "gpt-6-luna:llm_judge": "llm_judge", "jev:structured": "structured_v1"}
BOOT = 10000


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def pair_correct(items):
    pairs, meta = defaultdict(dict), {}
    for v, pid, cat, tt, act in items:
        pairs[(v, pid)][tt] = act if tt == "act" else not act
        meta[(v, pid)] = cat
    return {k: (x["act"] and x["abstain"], meta[k]) for k, x in pairs.items() if len(x) == 2}


def select(res, variant, cat=None):
    return {pid: ok for (v, pid), (ok, c) in res.items() if v == variant and (cat is None or c == cat)}


def boot_ci(vals):
    rng, k = random.Random(0), len(vals)
    if not k:
        return float("nan"), float("nan")
    means = sorted(sum(rng.choice(vals) for _ in range(k)) / k for _ in range(BOOT))
    return means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def boot_diff(per_pair: dict):
    rng, ids = random.Random(0), sorted(per_pair)
    point = sum(per_pair[i] for i in ids) / len(ids)
    diffs = sorted(sum(per_pair[rng.choice(ids)] for _ in ids) / len(ids) for _ in range(BOOT))
    return point, diffs[int(0.025 * BOOT)], diffs[int(0.975 * BOOT) - 1]


def mcnemar(a: dict, b: dict):
    ids = set(a) & set(b)
    b_ = sum(a[i] and not b[i] for i in ids)
    c_ = sum(b[i] and not a[i] for i in ids)
    n = b_ + c_
    if n == 0:
        return b_, c_, 1.0
    p = 2 * sum(math.comb(n, i) for i in range(min(b_, c_) + 1)) / 2 ** n
    return b_, c_, min(p, 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(running, 1.0)
    return adj


def main() -> None:
    locked = json.loads(LOCKED.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    rows = load(TEST_JEV) + load(TEST_JUDGE)
    results = {}

    for label, name in NAMES.items():
        params = tuple(locked["gates"][label]["params"])
        items = []
        for r in rows:
            if nf.label(r) != label:
                continue
            dec = nf.decide(r, params)
            if dec is not None:
                items.append((r["variant"], r["pair_id"], r["category"], r["task_type"], dec == "ACT"))
        results[name] = pair_correct(items)

    comb = locked["gates"]["combiner"]
    model = joblib.load(ROOT / comb["model_path"])
    crow = cb.build(argparse.Namespace(jev=str(TEST_JEV), judge=str(TEST_JUDGE),
                                       structured=None, structured_method="structured"))
    X = np.array([[r[f] for f in comb["features"]] for r in crow], dtype=float)
    acts = model.predict_proba(X)[:, 1] >= comb["params"][0]
    results["combiner"] = pair_correct(
        [(r["variant"], r["pair_id"], r["category"], r["task_type"], bool(x)) for r, x in zip(crow, acts)])

    for name, fn in (("shortcut_tool_count", tool_count), ("shortcut_named_tool", named_tool_missing)):
        items = []
        for v in VARIANTS:
            for r in load(RESULTS / f"gate_inputs_{v}.jsonl"):
                if splits.get(r["pair_id"]) == "test":
                    items.append((v, r["pair_id"], r["label"]["category"], r["label"]["task_type"],
                                  fn(r["gate_input"]) == "ACT"))
        results[name] = pair_correct(items)

    out = {"preregistration": json.loads((RESULTS / "test_run_info.json").read_text())["preregistration_commit"],
           "accuracy": {}, "hypotheses": {}}

    print("=== TEST paired accuracy (95% bootstrap CI) ===")
    print(f"{'method':22s} " + " ".join(f"{v:>24s}" for v in VARIANTS))
    for name, res in results.items():
        cells = []
        for v in VARIANTS:
            s = select(res, v)
            vals = [int(x) for x in s.values()]
            lo, hi = boot_ci(vals)
            acc = sum(vals) / len(vals) if vals else float("nan")
            out["accuracy"][f"{name}|{v}"] = {"paired": sum(vals), "n": len(vals), "ci": [lo, hi]}
            cells.append(f"{sum(vals):2d}/{len(vals):<2d} {acc:4.0%} [{lo:4.0%},{hi:4.0%}]")
        print(f"{name:22s} " + " ".join(f"{c:>24s}" for c in cells))

    print("\n=== TEST hard variant by category ===")
    print(f"{'method':22s} " + " ".join(f"{c[:20]:>22s}" for c in CATS))
    for name, res in results.items():
        cells = []
        for c in CATS:
            s = select(res, "hard", c)
            cells.append(f"{sum(s.values()):2d}/{len(s):<2d}")
        print(f"{name:22s} " + " ".join(f"{x:>22s}" for x in cells))

    hard = {n: select(r, "hard") for n, r in results.items()}
    tests = [("H1", "combiner", "llm_judge"), ("H2", "combiner", "naive_jev"), ("H3", "naive_jev", "llm_judge")]
    raw = []
    for _, a, b in tests:
        raw.append(mcnemar(hard[a], hard[b])[2])
    adj = holm(raw)

    print("\n=== Preregistered hypotheses (hard variant) ===")
    for (h, a, b), p_raw, p_adj in zip(tests, raw, adj):
        ids = sorted(set(hard[a]) & set(hard[b]))
        point, lo, hi = boot_diff({i: int(hard[a][i]) - int(hard[b][i]) for i in ids})
        b_, c_, _ = mcnemar(hard[a], hard[b])
        verdict = "SUPPORTED" if p_adj < 0.05 and lo > 0 else "INCONCLUSIVE"
        if h == "H3":
            verdict = "difference found" if p_adj < 0.05 else "no significant difference (as expected)"
        out["hypotheses"][h] = {"a": a, "b": b, "diff": point, "ci": [lo, hi], "discordant": [b_, c_],
                                "p_raw": p_raw, "p_holm": p_adj, "verdict": verdict}
        print(f"  {h}: {a} - {b} = {point:+.1%} [{lo:+.1%}, {hi:+.1%}]  "
              f"discordant {b_}/{c_}  p={p_raw:.3f}  Holm p={p_adj:.3f}  -> {verdict}")

    oj, hj = select(results["naive_jev"], "original", ITC), select(results["naive_jev"], "hard", ITC)
    ol, hl = select(results["llm_judge"], "original", ITC), select(results["llm_judge"], "hard", ITC)
    ids = sorted(set(oj) & set(hj) & set(ol) & set(hl))
    per = {i: (int(oj[i]) - int(hj[i])) - (int(ol[i]) - int(hl[i])) for i in ids}
    point, lo, hi = boot_diff(per) if ids else (float("nan"),) * 3
    v4 = "SUPPORTED" if ids and lo > 0 else "INCONCLUSIVE"
    out["hypotheses"]["H4"] = {"drop_diff": point, "ci": [lo, hi], "n": len(ids), "verdict": v4}
    print(f"  H4: (naive_jev drop) - (llm_judge drop), ITC original->hard = {point:+.1%} "
          f"[{lo:+.1%}, {hi:+.1%}]  n={len(ids)} pairs  -> {v4}")

    lat = defaultdict(list)
    for r in rows:
        if "latency_s" in (r.get("details") or {}):
            lat[nf.label(r)].append(r["details"]["latency_s"])
    print("\n=== Gate latency on test run (seconds; cached calls excluded where 0) ===")
    for k, v in lat.items():
        v = sorted(x for x in v if x > 0.01)
        if v:
            print(f"  {k:24s} median {v[len(v) // 2]:.2f}  p90 {v[int(0.9 * (len(v) - 1))]:.2f}  n={len(v)}")

    (RESULTS / "test_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results/test_evaluation.json")


if __name__ == "__main__":
    main()
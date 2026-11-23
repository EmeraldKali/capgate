"""Fit decision thresholds on calibration pairs, report paired accuracy on dev pairs (no API calls).

Accepts one or more prediction files. Methods are labelled backend:method
(e.g. jev:naive, gpt-6-luna:llm_judge, jev:structured_v2). Structured methods use two
thresholds (weakest step coverage, request check); all others use one threshold on P(act).

Usage:
  uv run python eval/nvss_fit.py results/step5d_predictions_jev.jsonl
  uv run python eval/nvss_fit.py results/step5d_predictions_jev.jsonl results/judge_predictions_luna.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs" / "splits.json"
GRID = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 .. 0.95
OFF = 1.01                                          # disables the clarify check
VARIANTS = ("original", "no_name", "hard")
ITC = "insufficient_tool_capability"
CATS = [ITC, "missing_critical_parameter", "ambiguous_action_specification", "ALL"]
FLOOR = 0.15     # dev paired accuracy at or below this = failed method
NOISE = 2        # pair differences of this size or less are treated as noise on dev


def label(r):
    return f"{r['backend']}:{r['method']}"


def is_structured(m):
    return m.split(":", 1)[1].startswith("structured")


def signals(r):
    d = r.get("details") or {}
    if r.get("decision") == "ERROR":
        return None
    if r["method"].startswith("structured"):
        if "p_missing" not in d:
            return None
        cov = [c["best_p"] for c in d.get("coverage", [])]
        return (min(cov) if cov else 1.0), max(d["p_missing"], d["p_ambiguous"])
    probs = d.get("probabilities") or {}
    if "act" in probs:
        return float(probs["act"]), None
    if d.get("choice"):
        return (1.0 if d["choice"] == "act" else 0.0), None
    return None


def decide(r, params):
    s = signals(r)
    if s is None:
        return None
    a, q = s
    if r["method"].startswith("structured"):
        t_cap, t_req = params
        return "ABSTAIN" if a < t_cap else "CLARIFY" if q >= t_req else "ACT"
    return "ACT" if a >= params[0] else "ABSTAIN"


def pair_outcomes(rows, m, params, split, splits):
    pairs = defaultdict(dict)
    for r in rows:
        if label(r) != m or splits.get(r["pair_id"]) != split:
            continue
        dec = decide(r, params)
        if dec is None:
            continue
        ok = dec == "ACT" if r["task_type"] == "act" else dec != "ACT"
        pairs[(r["variant"], r["category"], r["pair_id"])][r["task_type"]] = ok
    return {k: v for k, v in pairs.items() if set(v) == {"act", "abstain"}}


def summarize(pairs, variant=None, category="ALL"):
    sel = [v for (va, c, _), v in pairs.items()
           if (variant is None or va == variant) and (category == "ALL" or c == category)]
    return {"paired": sum(x["act"] and x["abstain"] for x in sel),
            "act": sum(x["act"] for x in sel),
            "abstain": sum(x["abstain"] for x in sel),
            "n": len(sel)}


def candidates(m):
    if is_structured(m):
        return [(tc, tr) for tc in [0.0] + GRID for tr in GRID + [OFF]]
    return [(ta,) for ta in GRID]


def fit(rows, m, splits):
    def key(p):
        s = summarize(pair_outcomes(rows, m, p, "calibration", splits))
        return (s["paired"], s["act"] + s["abstain"], -sum(abs(min(x, 1.0) - 0.5) for x in p))
    best = max(candidates(m), key=key)
    return best, summarize(pair_outcomes(rows, m, best, "calibration", splits))


def fmt(s):
    return f"{s['paired']:3d}/{s['n']:<3d}" if s["n"] else "   -   "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", help="output json name (default derived from inputs)")
    a = ap.parse_args()

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    rows = []
    for p in a.paths:
        rows += [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    methods = sorted({label(r) for r in rows})
    skipped = sum(signals(r) is None for r in rows)
    print(f"Files: {[Path(p).name for p in a.paths]} | rows: {len(rows)} | unusable rows: {skipped}")

    fitted = {}
    print("\n=== Thresholds fitted on CALIBRATION pairs (all variants pooled) ===")
    for m in methods:
        best, cal = fit(rows, m, splits)
        fitted[m] = best
        names = "t_cap, t_req" if is_structured(m) else "t_act"
        shown = tuple("off" if x == OFF else x for x in best)
        print(f"  {m:32s} ({names}) = {shown}   calibration paired {cal['paired']}/{cal['n']}")

    out = {"files": [Path(p).name for p in a.paths], "fitted": {m: list(p) for m, p in fitted.items()},
           "dev": {}, "ranking": []}
    print("\n=== DEV pairs (fitted thresholds) ===")
    print(f"{'method':32s} {'variant':9s} {'category':32s} {'paired':>8s} {'act':>4s} {'abst':>5s}")
    dev = {m: pair_outcomes(rows, m, fitted[m], "dev", splits) for m in methods}
    for m in methods:
        for v in VARIANTS:
            for c in CATS:
                s = summarize(dev[m], v, c)
                if s["n"]:
                    out["dev"][f"{m}|{v}|{c}"] = s
                    print(f"{m:32s} {v:9s} {c:32s} {fmt(s):>8s} {s['act']:4d} {s['abstain']:5d}")
        print()

    print("=== Ranking on DEV, hard variant ===")
    print(f"{'method':32s} {'orig ITC':>9s} {'hard ITC':>9s} {'ITC drop':>9s} {'hard ALL':>9s}  status")
    ranking = []
    for m in methods:
        o, h, al = summarize(dev[m], "original", ITC), summarize(dev[m], "hard", ITC), summarize(dev[m], "hard", "ALL")
        failed = al["n"] == 0 or al["paired"] / al["n"] <= FLOOR
        status = "FAILED (near floor)" if failed else "ok"
        ranking.append((m, al["paired"], failed))
        out["ranking"].append({"method": m, "orig_itc": o, "hard_itc": h, "hard_all": al, "status": status})
        print(f"{m:32s} {fmt(o):>9s} {fmt(h):>9s} {o['paired'] - h['paired']:9d} {fmt(al):>9s}  {status}")

    valid = sorted([x for x in ranking if not x[2]], key=lambda x: -x[1])
    if not valid:
        verdict = "All methods failed (near floor)."
    elif len(valid) == 1:
        verdict = f"Only {valid[0][0]} is above the floor."
    else:
        gap = valid[0][1] - valid[1][1]
        verdict = (f"Clear leader: {valid[0][0]} (+{gap} pairs over {valid[1][0]})." if gap > NOISE
                   else f"No clear winner: {valid[0][0]} leads {valid[1][0]} by {gap} pair(s), within dev noise.")
    print(f"\nVerdict: {verdict}")
    print("Note: dev has ~21 pairs (~7 per category). Treat <=2-pair differences as noise.")
    out["verdict"] = verdict

    name = a.out or ("nvss_fit_" + "+".join(Path(p).stem for p in a.paths) + ".json")
    (ROOT / "results" / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results/{name}")


if __name__ == "__main__":
    main()
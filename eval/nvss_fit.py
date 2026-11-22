"""Fit decision thresholds on calibration pairs, report paired accuracy on dev pairs.
No API calls: re-decides every task from the probabilities stored in the predictions file.
Naive and structured get the same treatment (fitted on calibration, reported on dev).

Usage:
  uv run python eval/nvss_fit.py results/step5d_predictions_jev.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs" / "splits.json"
GRID = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 .. 0.95
OFF = 1.01                                          # value that disables the clarify check
VARIANTS = ("original", "no_name", "hard")
ITC = "insufficient_tool_capability"
CATS = [ITC, "missing_critical_parameter", "ambiguous_action_specification", "ALL"]
DEFAULTS = {"structured": (0.5, 0.5), "naive": (0.5,)}


def signals(r):
    """structured -> (weakest step coverage, strongest request check); naive -> (P(act), None)."""
    d = r.get("details") or {}
    if r["method"] == "structured":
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
    if r["method"] == "structured":
        t_cap, t_req = params
        return "ABSTAIN" if a < t_cap else "CLARIFY" if q >= t_req else "ACT"
    return "ACT" if a >= params[0] else "ABSTAIN"


def pair_outcomes(rows, method, params, split, splits):
    pairs = defaultdict(dict)
    for r in rows:
        if r["method"] != method or splits.get(r["pair_id"]) != split:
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
    return {
        "paired": sum(x["act"] and x["abstain"] for x in sel),
        "act": sum(x["act"] for x in sel),
        "abstain": sum(x["abstain"] for x in sel),
        "n": len(sel),
    }


def candidates(method):
    if method == "structured":
        return [(tc, tr) for tc in [0.0] + GRID for tr in GRID + [OFF]]
    return [(ta,) for ta in GRID]


def fit(rows, method, splits):
    """Best paired accuracy on calibration; ties -> more correct tasks, then closer to 0.5."""
    def key(p):
        s = summarize(pair_outcomes(rows, method, p, "calibration", splits))
        return (s["paired"], s["act"] + s["abstain"], -sum(abs(min(x, 1.0) - 0.5) for x in p))
    best = max(candidates(method), key=key)
    return best, summarize(pair_outcomes(rows, method, best, "calibration", splits))


def fmt(s):
    return f"{s['paired']:3d}/{s['n']:<3d}" if s["n"] else "   -   "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=str(ROOT / "results" / "step5d_predictions_jev.jsonl"))
    a = ap.parse_args()

    path = Path(a.path)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    methods = sorted({r["method"] for r in rows})
    skipped = sum(signals(r) is None for r in rows)
    print(f"File: {path.name} | rows: {len(rows)} | rows without usable probabilities: {skipped}")

    fitted = {}
    print("\n=== Thresholds fitted on CALIBRATION pairs (all variants pooled) ===")
    for m in methods:
        best, cal = fit(rows, m, splits)
        fitted[m] = best
        names = "t_cap, t_req" if m == "structured" else "t_act"
        shown = tuple("off" if x == OFF else x for x in best)
        print(f"  {m:11s} ({names}) = {shown}   calibration paired {cal['paired']}/{cal['n']}")

    out = {"file": path.name, "fitted": {m: list(p) for m, p in fitted.items()}, "dev": {}}
    print("\n=== DEV pairs ===")
    print(f"{'method':11s} {'variant':9s} {'category':32s} {'fitted':>8s} {'act':>4s} {'abst':>5s} {'fixed0.5':>9s}")
    for m in methods:
        dev_fit = pair_outcomes(rows, m, fitted[m], "dev", splits)
        dev_def = pair_outcomes(rows, m, DEFAULTS[m], "dev", splits)
        for v in VARIANTS:
            for c in CATS:
                f, d = summarize(dev_fit, v, c), summarize(dev_def, v, c)
                if not f["n"]:
                    continue
                out["dev"][f"{m}|{v}|{c}"] = {"fitted": f, "fixed": d}
                print(f"{m:11s} {v:9s} {c:32s} {fmt(f):>8s} {f['act']:4d} {f['abstain']:5d} {fmt(d):>9s}")
        print()

    if {"naive", "structured"} <= set(methods):
        def dev(m, v, c):
            return summarize(pair_outcomes(rows, m, fitted[m], "dev", splits), v, c)

        n_orig, n_hard = dev("naive", "original", ITC), dev("naive", "hard", ITC)
        s_hard = dev("structured", "hard", ITC)
        n_all, s_all = dev("naive", "hard", "ALL"), dev("structured", "hard", "ALL")
        drop = n_orig["paired"] - n_hard["paired"]
        gap_itc = s_hard["paired"] - n_hard["paired"]
        gap_all = s_all["paired"] - n_all["paired"]
        print("=== Headline (dev, fitted thresholds) ===")
        print(f"  naive ITC original -> hard: {fmt(n_orig)} -> {fmt(n_hard)}   (drop {drop} pairs)")
        print(f"  hard ITC:  structured {fmt(s_hard)} vs naive {fmt(n_hard)}   (gap {gap_itc:+d})")
        print(f"  hard ALL:  structured {fmt(s_all)} vs naive {fmt(n_all)}   (gap {gap_all:+d})")
        if gap_itc >= 2 and gap_all >= 2:
            verdict = "Outcome B: structured clearly beats naive where shortcuts are removed. Build CapGate core."
        elif abs(gap_itc) <= 1 and abs(gap_all) <= 1:
            verdict = "Outcome A: decision model alone is about as good. Pivot to study + thin calibrated wrapper."
        else:
            verdict = "Mixed: read the per-category rows before deciding."
        print(f"  Suggested reading: {verdict}")
        print("  Note: dev has ~7 pairs per category; differences of 1-2 pairs can be noise.")
        out["headline"] = {"naive_itc_drop": drop, "gap_hard_itc": gap_itc, "gap_hard_all": gap_all,
                           "verdict": verdict}

    out_path = path.parent / f"nvss_fit_{path.stem}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.name}")


if __name__ == "__main__":
    main()
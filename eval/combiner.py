"""Optional calibrated combiner over existing signals (no API calls).

Grouped 5-fold CV over calibration+dev pairs: all variants and both twins of a pair stay in one fold.
Every method (combiner and baselines) has its thresholds fitted on the training folds only.

Usage:
  uv run python eval/combiner.py \
    --jev results/step5d_predictions_jev.jsonl \
    --judge results/judge_predictions_luna.jsonl \
    --structured results/structured_v2_predictions_jev.jsonl --structured-method structured_v2
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = [round(0.05 * i, 2) for i in range(1, 20)]
VARIANTS = ("original", "no_name", "hard")
ITC = "insufficient_tool_capability"
FEATS = ["naive_p", "judge_p", "s_min", "s_mean", "p_missing", "p_ambiguous", "n_steps", "n_dropped"]


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def p_act(d):
    probs = d.get("probabilities") or {}
    if "act" in probs:
        return float(probs["act"])
    return 1.0 if d.get("choice") == "act" else 0.0


def meta(r):
    return {k: r[k] for k in ("pair_id", "variant", "category", "task_type", "task_uid")}


def build(a):
    by = defaultdict(dict)
    for r in load(a.jev):
        if r["method"] == "naive" and r["decision"] != "ERROR":
            by[(r["variant"], r["task_uid"])].update(meta(r), naive_p=p_act(r["details"]))
    for r in load(a.judge):
        if r["method"] == "llm_judge" and r["decision"] != "ERROR":
            by[(r["variant"], r["task_uid"])].update(meta(r), judge_p=p_act(r["details"]))
    for r in load(a.structured or a.jev):
        if r["method"] == a.structured_method and r["decision"] != "ERROR":
            d = r["details"]
            cov = [c["best_p"] for c in d.get("coverage", [])]
            by[(r["variant"], r["task_uid"])].update(
                meta(r), s_min=min(cov) if cov else 1.0, s_mean=sum(cov) / len(cov) if cov else 1.0,
                p_missing=d["p_missing"], p_ambiguous=d["p_ambiguous"],
                n_steps=len(cov), n_dropped=len(d.get("dropped_steps", [])))
    rows = [v for v in by.values() if all(f in v for f in FEATS)]
    types = defaultdict(set)
    for r in rows:
        types[(r["variant"], r["pair_id"])].add(r["task_type"])
    return [r for r in rows if types[(r["variant"], r["pair_id"])] == {"act", "abstain"}]


def paired_correct(rows, act):
    pairs = defaultdict(dict)
    for r, x in zip(rows, act):
        pairs[(r["variant"], r["pair_id"])][r["task_type"]] = x if r["task_type"] == "act" else not x
    return {k: v["act"] and v["abstain"] for k, v in pairs.items() if len(v) == 2}


def n_paired(rows, act):
    return sum(paired_correct(rows, act).values())


class Threshold:
    def __init__(self, col):
        self.col = col

    def fit(self, tr):
        self.t = max(GRID, key=lambda t: (n_paired(tr, [r[self.col] >= t for r in tr]), -abs(t - 0.5)))
        return self

    def predict(self, rows):
        return [r[self.col] >= self.t for r in rows]


class Structured:
    @staticmethod
    def _pred(rows, p):
        return [r["s_min"] >= p[0] and max(r["p_missing"], r["p_ambiguous"]) < p[1] for r in rows]

    def fit(self, tr):
        cands = [(tc, tq) for tc in [0.0] + GRID for tq in GRID + [1.01]]
        self.p = max(cands, key=lambda p: (n_paired(tr, self._pred(tr, p)),
                                           -abs(p[0] - 0.5) - abs(min(p[1], 1.0) - 0.5)))
        return self

    def predict(self, rows):
        return self._pred(rows, self.p)


class Combiner:
    def fit(self, tr):
        X = np.array([[r[f] for f in FEATS] for r in tr], dtype=float)
        y = np.array([r["task_type"] == "act" for r in tr])
        self.m = make_pipeline(StandardScaler(),
                               LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(X, y)
        p = self.m.predict_proba(X)[:, 1]
        self.t = max(GRID, key=lambda t: (n_paired(tr, list(p >= t)), -abs(t - 0.5)))
        return self

    def predict(self, rows):
        X = np.array([[r[f] for f in FEATS] for r in rows], dtype=float)
        return list(self.m.predict_proba(X)[:, 1] >= self.t)


METHODS = {
    "naive_jev": lambda: Threshold("naive_p"),
    "llm_judge": lambda: Threshold("judge_p"),
    "structured": Structured,
    "combiner": Combiner,
}


def cross_val(rows, make, k):
    pred = [None] * len(rows)
    for tr, te in GroupKFold(n_splits=k).split(rows, groups=[r["pair_id"] for r in rows]):
        m = make().fit([rows[i] for i in tr])
        for i, x in zip(te, m.predict([rows[i] for i in te])):
            pred[i] = x
    return pred


def per_pair(rows, pred, variant, category=None):
    pc = paired_correct(rows, pred)
    cats = {(r["variant"], r["pair_id"]): r["category"] for r in rows}
    return {pid: ok for (v, pid), ok in pc.items()
            if v == variant and (category is None or cats[(v, pid)] == category)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--structured")
    ap.add_argument("--structured-method", default="structured")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    rows = build(a)
    n_pairs = len({r["pair_id"] for r in rows})
    print(f"Rows: {len(rows)} | pairs: {n_pairs} | structured method: {a.structured_method}")

    preds = {m: cross_val(rows, make, a.folds) for m, make in METHODS.items()}
    print(f"\n=== Cross-validated paired accuracy ({a.folds}-fold, grouped by pair) ===")
    print(f"{'method':12s} " + " ".join(f"{v:>14s}" for v in VARIANTS) + f" {'hard ITC':>10s}")
    for m in METHODS:
        cells = []
        for v in VARIANTS:
            pp = per_pair(rows, preds[m], v)
            cells.append(f"{sum(pp.values()):3d}/{len(pp):<3d}({sum(pp.values()) / max(len(pp), 1):4.0%})")
        itc = per_pair(rows, preds[m], "hard", ITC)
        print(f"{m:12s} " + " ".join(f"{c:>14s}" for c in cells) + f" {sum(itc.values()):4d}/{len(itc):<4d}")

    hard = {m: per_pair(rows, preds[m], "hard") for m in METHODS}
    best = max((m for m in METHODS if m != "combiner"), key=lambda m: sum(hard[m].values()))
    ids = sorted(set(hard["combiner"]) & set(hard[best]))
    diff = np.mean([hard["combiner"][i] for i in ids]) - np.mean([hard[best][i] for i in ids])
    rng = random.Random(0)
    boots = []
    for _ in range(a.boot):
        s = [rng.choice(ids) for _ in ids]
        boots.append(np.mean([hard["combiner"][i] for i in s]) - np.mean([hard[best][i] for i in s]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nHard variant: combiner - {best} = {diff:+.1%}  (95% CI {lo:+.1%} to {hi:+.1%}, n={len(ids)} pairs)")

    ok = diff >= 0.05 and lo > 0
    print(f"Pre-registered criterion (>= +5 points and CI excludes 0): {'MET' if ok else 'NOT MET'}")

    full = Combiner().fit(rows)
    coefs = full.m.named_steps["logisticregression"].coef_[0]
    print("\nCombiner coefficients (standardized features, fit on all rows; for the README):")
    for f, c in sorted(zip(FEATS, coefs), key=lambda x: -abs(x[1])):
        print(f"  {f:12s} {c:+.3f}")


if __name__ == "__main__":
    main()
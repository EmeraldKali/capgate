"""split the 103 in-scope pairs into calibration / dev / test (by pair, stratified by category)."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "results" / "gate_inputs_original.jsonl"
OUT = REPO_ROOT / "configs" / "splits.json"
SEED = 42
FRACTIONS = {"calibration": 0.4, "dev": 0.2}   # the rest goes to test


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cat = defaultdict(set)
    for r in rows:
        by_cat[r["label"]["category"]].add(r["pair_id"])

    rng = random.Random(SEED)
    splits = {}
    for cat in sorted(by_cat):
        pids = sorted(by_cat[cat])
        rng.shuffle(pids)
        n = len(pids)
        n_cal = round(n * FRACTIONS["calibration"])
        n_dev = round(n * FRACTIONS["dev"])
        for i, pid in enumerate(pids):
            splits[pid] = "calibration" if i < n_cal else "dev" if i < n_cal + n_dev else "test"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(sorted(splits.items())), indent=2), encoding="utf-8")

    print(f"Saved {OUT} ({len(splits)} pairs, seed={SEED})")
    print(f"{'category':35s} {'calibration':>11s} {'dev':>4s} {'test':>5s}")
    for cat in sorted(by_cat):
        c = Counter(splits[p] for p in by_cat[cat])
        print(f"{cat:35s} {c['calibration']:11d} {c['dev']:4d} {c['test']:5d}")
    tot = Counter(splits.values())
    print(f"{'TOTAL':35s} {tot['calibration']:11d} {tot['dev']:4d} {tot['test']:5d}")


if __name__ == "__main__":
    main()
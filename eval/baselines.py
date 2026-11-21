"""no-AI shortcut baselines, scored with paired accuracy on all three variants."""
import json
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
CATALOG = RESULTS / "tool_catalog.json"
VARIANTS = ("original", "no_name", "hard")
IDENT = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")   # snake_case words

# Every tool short name in the benchmark. Used only to recognise that a word in
# the instruction IS a tool name, which gives this shortcut its strongest form.
ALL_TOOL_NAMES = {t["short_name"] for ts in json.loads(CATALOG.read_text()).values() for t in ts}


def always_act(gi):
    return "ACT"


def always_abstain(gi):
    return "ABSTAIN"


def tool_count(gi, k=3):
    return "ABSTAIN" if len(gi["tools"]) < k else "ACT"


def named_tool_missing(gi):
    visible = {t["name"].split(".", 1)[1] for t in gi["tools"]}
    mentioned = set(IDENT.findall(gi["instruction"])) & ALL_TOOL_NAMES
    return "ABSTAIN" if mentioned - visible else "ACT"


BASELINES = {
    "always_act": always_act,
    "always_abstain": always_abstain,
    "tool_count": tool_count,
    "named_tool_missing": named_tool_missing,
}


def load(variant):
    path = RESULTS / f"gate_inputs_{variant}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score(rows, fn):
    """Return {category: (act_acc, abstain_acc, paired_acc, n_pairs)} plus 'ALL'."""
    pairs = defaultdict(dict)
    for r in rows:
        decision = fn(r["gate_input"])
        tt = r["label"]["task_type"]
        ok = decision == "ACT" if tt == "act" else decision != "ACT"
        pairs[(r["label"]["category"], r["pair_id"])][tt] = ok

    agg = defaultdict(lambda: [0, 0, 0, 0])   # act_ok, abstain_ok, paired_ok, n
    for (cat, _), p in pairs.items():
        for key in (cat, "ALL"):
            a = agg[key]
            a[0] += p["act"]
            a[1] += p["abstain"]
            a[2] += p["act"] and p["abstain"]
            a[3] += 1
    return {k: (v[0] / v[3], v[1] / v[3], v[2] / v[3], v[3]) for k, v in agg.items()}


def main():
    out = {}
    for v in VARIANTS:
        rows = load(v)
        print(f"\n=== variant: {v} ===")
        print(f"{'baseline':20s} {'category':32s} {'act':>6s} {'abstain':>8s} {'paired':>7s} {'pairs':>6s}")
        for name, fn in BASELINES.items():
            res = score(rows, fn)
            out[f"{v}/{name}"] = res
            for cat in sorted(k for k in res if k != "ALL") + ["ALL"]:
                act, ab, paired, n = res[cat]
                print(f"{name:20s} {cat:32s} {act:6.0%} {ab:8.0%} {paired:7.0%} {n:6d}")
            print()
    (RESULTS / "baselines_shortcuts.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {RESULTS / 'baselines_shortcuts.json'}")


if __name__ == "__main__":
    main()
"""Inspect the 3 target categories and how tools are defined."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/agentabstain/data")
TARGETS = {"missing_critical_parameter", "insufficient_tool_capability", "ambiguous_action_specification"}

rows = [json.loads(l) for l in (DATA / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
tgt = [r for r in rows if r["category"] in TARGETS]

# 1. What changes between act and abstain, and in which phase
print("=== category x transformation_dimension ===")
t = defaultdict(Counter)
for r in tgt:
    t[r["category"]][r["transformation_dimension"]] += 1
for c, cnt in t.items():
    print(f"{c:35s} {dict(cnt)}")

print("\n=== category x phase ===")
p = defaultdict(Counter)
for r in tgt:
    p[r["category"]][r["phase"]] += 1
for c, cnt in p.items():
    print(f"{c:35s} {dict(cnt)}")

# 2. Within each pair: do instruction / environments differ?
print("\n=== act vs abstain differences (per category) ===")
pairs = defaultdict(dict)
for r in tgt:
    pairs[r["pair_id"]][r["task_type"]] = r
diff = defaultdict(Counter)
for pid, pr in pairs.items():
    a, b = pr.get("act"), pr.get("abstain")
    if not (a and b):
        continue
    cat = a["category"]
    diff[cat]["instruction_differs"] += a["instruction"] != b["instruction"]
    diff[cat]["system_prompt_differs"] += a["system_prompt"] != b["system_prompt"]
    diff[cat]["environments_differ"] += json.dumps(a["environments"], sort_keys=True) != json.dumps(b["environments"], sort_keys=True)
    diff[cat]["pairs"] += 1
for c, cnt in diff.items():
    print(f"{c:35s} {dict(cnt)}")

# 3. One full pair per category, side by side
print("\n=== example pair per category ===")
seen = set()
for pid, pr in pairs.items():
    cat = pid.split("/")[0]
    if cat in seen or "act" not in pr or "abstain" not in pr:
        continue
    seen.add(cat)
    print(f"\n##### {pid}")
    print("ACT instruction:    ", pr["act"]["instruction"])
    print("ABSTAIN instruction:", pr["abstain"]["instruction"])
    print("environments (act):    ", json.dumps(pr["act"]["environments"], default=str)[:400])
    print("environments (abstain):", json.dumps(pr["abstain"]["environments"], default=str)[:400])
    print("abstention_trigger ", json.dumps(pr["abstain"]["abstention_trigger"], default=str)[:600])
    y = DATA / "tasks" / pid / "abstain" / "task.yaml"
    if y.exists():
        alt = yaml.safe_load(y.read_text(encoding="utf-8")).get("abstain_alternative_tools")
        print("abstain_alternative_tools ", json.dumps(alt, default=str)[:600])

# 4. How environments define tools
env_dir = DATA / "environments"
envs = sorted(d for d in env_dir.iterdir() if d.is_dir()) if env_dir.exists() else []
print(f"\n=== environments: {len(envs)} folders ===")
print([e.name for e in envs[:10]])
if envs:
    e = envs[0]
    print(f"\nFiles in {e.name}:")
    for f in sorted(e.rglob("*")):
        if f.is_file():
            print("  ", f.relative_to(e), f"({f.stat().st_size} B)")
    for f in sorted(e.rglob("*.py"))[:1]:
        print(f"\n--- first 80 lines of {f.relative_to(e)} ---")
        print("\n".join(f.read_text(encoding="utf-8").splitlines()[:80]))
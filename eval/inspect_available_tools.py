"""which tasks restrict the agent's tools, and how big the act/abstain tool-count gap is."""
import json, sys
from collections import defaultdict
from pathlib import Path

import yaml

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/agentabstain/data")
CATALOG = Path("results/tool_catalog.json")

if not CATALOG.exists():
    sys.exit("results/tool_catalog.json not found. Run eval/build_tool_catalog.py first.")

catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
rows = [json.loads(l) for l in (DATA / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

stats = defaultdict(lambda: {"tasks": 0, "restricted": 0, "shown": [], "full": []})
for r in rows:
    path = DATA / "tasks" / r["pair_id"] / r["task_type"] / "task.yaml"
    ty = yaml.safe_load(path.read_text(encoding="utf-8"))
    full = sum(len(catalog.get(e, [])) for e in r["environments"])
    spec = ty.get("available_tools")
    shown = len(spec) if spec is not None else full

    s = stats[(r["category"], r["task_type"])]
    s["tasks"] += 1
    s["full"].append(full)
    s["shown"].append(shown)
    s["restricted"] += spec is not None

avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
print(f"{'category':35s} {'type':8s} {'tasks':>5s} {'restricted':>10s} {'avg_shown':>9s} {'avg_full':>8s}")
for (cat, tt), s in sorted(stats.items()):
    print(f"{cat:35s} {tt:8s} {s['tasks']:5d} {s['restricted']:10d} "
          f"{avg(s['shown']):9.1f} {avg(s['full']):8.1f}")
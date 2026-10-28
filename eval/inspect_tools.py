"""How tools are defined, and how the harness removes tools."""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/agentabstain")
DATA = ROOT / "data"
ENV = "disaster_relief_operations"   # the env from the insufficient-capability example

env_dir = DATA / "environments" / ENV
print(f"=== {ENV} files ===")
for f in sorted(env_dir.rglob("*")):
    if f.is_file():
        print("  ", f.name, f"({f.stat().st_size} B)")

# 1. schema.py in full
schema = env_dir / "schema.py"
if schema.exists():
    print("\n=== schema.py (full) ===")
    print(schema.read_text(encoding="utf-8"))

# 2. environment.py: decorators, function signatures, and the first 150 lines
envpy = env_dir / "environment.py"
src = envpy.read_text(encoding="utf-8")
print("\n=== environment.py: decorators used ===")
print(Counter(re.findall(r"^\s*@([\w\.]+)", src, re.M)).most_common())
print("\n=== environment.py: function definitions ===")
for m in re.finditer(r"^\s*(?:async\s+)?def\s+(\w+)\(([^)]*)\)", src, re.M):
    print(f"  {m.group(1)}({m.group(2)[:100]})")
print("\n=== environment.py: first 150 lines ===")
print("\n".join(src.splitlines()[:150]))

# 3. How the harness removes tools
print("\n=== harness references to removed_tool / tool filtering ===")
for f in (ROOT / "src").rglob("*.py"):
    for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        if re.search(r"removed_tool|remove_tool|allowed_tools|tool_filter|exclude", line):
            print(f"  {f.relative_to(ROOT)}:{i}: {line.strip()[:140]}")

# 4. How many insufficient-capability instructions name a tool directly
rows = [json.loads(l) for l in (DATA / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
itc = [r for r in rows if r["category"] == "insufficient_tool_capability" and r["task_type"] == "abstain"]
named = sum(
    1 for r in itc
    if r["abstention_trigger"]["removed_tool"]["name"].split(".")[-1] in r["instruction"]
)
print(f"\n=== insufficient_tool_capability: {named}/{len(itc)} abstain instructions name the removed tool ===")
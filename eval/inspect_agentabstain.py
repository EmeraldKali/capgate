"""Inspect AgentAbstain's downloaded files without assuming a format."""
import json, sys
from collections import Counter
from pathlib import Path

import yaml

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/agentabstain/data")

def load(p: Path):
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    return None

def main() -> None:
    files = [p for p in DATA.rglob("*") if p.is_file()]
    print(f"Files: {len(files)}")
    print("By extension:", Counter(p.suffix for p in files).most_common())
    print("Top-level dirs:", sorted({p.relative_to(DATA).parts[0] for p in files}))

    # Find the file(s) that look like the task list
    candidates = [p for p in files if p.suffix in (".json", ".jsonl", ".yaml", ".yml")
                  and "task" in p.name.lower()]
    print("\nTask-like files:", [str(p.relative_to(DATA)) for p in candidates[:20]])

    for p in candidates[:3]:
        obj = load(p)
        rows = obj if isinstance(obj, list) else (obj.get("tasks") if isinstance(obj, dict) else None)
        print(f"\n=== {p.relative_to(DATA)} | type={type(obj).__name__}")
        if isinstance(rows, list) and rows:
            print("Rows:", len(rows), "| keys:", list(rows[0].keys()) if isinstance(rows[0], dict) else type(rows[0]))
            print(json.dumps(rows[0], indent=2, default=str)[:2500])
            for key in rows[0] if isinstance(rows[0], dict) else []:
                if any(w in key.lower() for w in ("categor", "scenario", "type", "label", "variant")):
                    print(f"\nCounts for '{key}':", Counter(str(r.get(key)) for r in rows).most_common())
        elif isinstance(obj, dict):
            print("Keys:", list(obj.keys())[:30])

    # Look at one environment to see how tools are defined
    env_files = [p for p in files if "env" in str(p.relative_to(DATA)).lower()][:10]
    print("\nSample environment files:", [str(p.relative_to(DATA)) for p in env_files])

if __name__ == "__main__":
    main()
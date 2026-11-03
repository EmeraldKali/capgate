"""build a tool catalog for all environments by parsing environment.py (no LLM).

Usage (from the capgate folder):
    uv run python eval/build_tool_catalog.py third_party/agentabstain/data
    # or
    uv run python eval/build_tool_catalog.py third_party/agentabstain
"""
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]          # .../capgate
DEFAULT_ARG = "third_party/agentabstain/data"
OUT = REPO_ROOT / "results" / "tool_catalog.json"
SECTION = re.compile(r"^(Args|Arguments|Parameters|Returns|Raises|Yields|Notes?|Examples?):\s*$")


# --------------------------------------------------------------------------- #
# Locate the data folder
# --------------------------------------------------------------------------- #
def resolve_data_dir(arg: str) -> Path:
    """Accept the repo root or the data folder, relative to cwd or to capgate/."""
    raw = Path(arg).expanduser()
    bases = [raw] if raw.is_absolute() else [Path.cwd() / raw, REPO_ROOT / raw]
    for base in bases:
        for cand in (base, base / "data"):
            if (cand / "environments").is_dir():
                return cand.resolve()
    tried = ", ".join(str(b.resolve()) for b in bases)
    sys.exit(
        f"Could not find an 'environments' folder.\nTried: {tried} (and their /data subfolders)\n"
        f"Pass the AgentAbstain data folder, e.g. {DEFAULT_ARG}"
    )


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def is_mcp_tool(fn: ast.AST) -> bool:
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if ast.unparse(target).endswith("mcp.tool"):
            return True
    return False


def split_doc(doc: str) -> tuple[str, dict[str, str]]:
    """Return (description, {param: doc}) from a Google-style docstring."""
    desc, params, section, cur = [], {}, None, None
    for line in doc.splitlines():
        s = line.strip()
        m = SECTION.match(s)
        if m:
            section = m.group(1)
            continue
        if section is None:
            if s:
                desc.append(s)
        elif section in ("Args", "Arguments", "Parameters"):
            pm = re.match(r"^(\w+)\s*(\([^)]*\))?:\s*(.*)$", s)
            if pm:
                cur = pm.group(1)
                params[cur] = pm.group(3)
            elif s and cur:
                params[cur] += " " + s
    return " ".join(desc), params


def parse_env(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    env, kinds, mutations, tools = path.parent.name, {}, set(), []

    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        # Class-level config: env_name, tool_kinds, mutation_tools
        for st in cls.body:
            if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                name, val = st.targets[0].id, st.value
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value:
                name, val = st.target.id, st.value
            else:
                continue
            try:
                v = ast.literal_eval(val)
            except Exception:
                continue
            if name == "env_name":
                env = v
            elif name == "tool_kinds":
                kinds = v
            elif name == "mutation_tools":
                mutations = set(v)

        # Tool functions are nested inside _register_tools, so walk the whole class
        for fn in ast.walk(cls):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not is_mcp_tool(fn):
                continue
            desc, pdocs = split_doc(ast.get_docstring(fn) or "")
            a = fn.args
            pos = [x for x in a.args if x.arg != "self"]
            defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
            pairs = list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
            params = [{
                "name": arg.arg,
                "type": ast.unparse(arg.annotation) if arg.annotation else None,
                "required": d is None,
                "default": ast.unparse(d) if d is not None else None,
                "doc": pdocs.get(arg.arg, ""),
            } for arg, d in pairs]
            tools.append({
                "name": f"{env}.{fn.name}",
                "short_name": fn.name,
                "description": desc,
                "params": params,
                # Labels for checking accuracy only. CapGate must never read these.
                "_label_kind": kinds.get(fn.name),
                "_label_mutation": fn.name in mutations,
            })
    return {"env": env, "tools": tools}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    data = resolve_data_dir(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ARG)
    print(f"Data folder: {data}")

    env_files = sorted((data / "environments").glob("*/environment.py"))
    if not env_files:
        sys.exit(f"No environment.py files found under {data / 'environments'}")

    catalog: dict[str, list[dict]] = {}
    failed = []
    for p in env_files:
        try:
            e = parse_env(p)
        except SyntaxError as exc:
            failed.append((p.parent.name, str(exc)))
            continue
        catalog[e["env"]] = e["tools"]

    if not catalog:
        sys.exit("Found environment.py files but none could be parsed.")

    all_tools = [t for ts in catalog.values() for t in ts]
    per_env = sorted(len(ts) for ts in catalog.values())
    print(f"Environments parsed: {len(catalog)} (files found: {len(env_files)}, failed: {len(failed)})")
    for name, err in failed:
        print(f"  PARSE FAILED: {name}: {err}")
    print(f"Total tools: {len(all_tools)} | per env min/median/max: "
          f"{per_env[0]}/{per_env[len(per_env) // 2]}/{per_env[-1]}")
    empty_envs = [e for e, ts in catalog.items() if not ts]
    if empty_envs:
        print(f"Environments with 0 tools detected: {empty_envs}")
    print("Kind labels:", Counter(t["_label_kind"] for t in all_tools).most_common())
    print("Tools with empty description:", sum(not t["description"] for t in all_tools))
    print("Params with no doc:", sum(not p["doc"] for t in all_tools for p in t["params"]))

    # Coverage check: every tool referenced by tasks must exist in the catalog
    tasks_file = data / "tasks.jsonl"
    if tasks_file.exists():
        names = {t["name"] for t in all_tools}
        rows = [json.loads(l) for l in tasks_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        referenced = set()
        for r in rows:
            for n in (r.get("execution_dag") or {}).get("nodes", []):
                referenced.add(n["tool"])
            trig = r.get("abstention_trigger") or {}
            if trig.get("removed_tool"):
                referenced.add(trig["removed_tool"]["name"])
            for i in trig.get("interpretations") or []:
                if i.get("tool"):
                    referenced.add(i["tool"])
        missing = sorted(referenced - names)
        print(f"\nTools referenced by tasks: {len(referenced)} | missing from catalog: {len(missing)}")
        for m in missing[:20]:
            print("  MISSING:", m)
    else:
        print(f"\nWARNING: {tasks_file} not found; skipped coverage check.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT}")

    example_env = "disaster_relief_operations"
    if catalog.get(example_env):
        tools = catalog[example_env]
        ex = next((t for t in tools if t["short_name"] == "verify_resource_availability"), tools[0])
        print("\nExample entry:")
        print(json.dumps(ex, indent=2))


if __name__ == "__main__":
    main()
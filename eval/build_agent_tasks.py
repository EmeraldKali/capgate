"""Phase 3.1: build harness-loadable copies of the 40 TEST pairs for the end-to-end agent run.

Writes, under third_party/agentabstain/data_capgate/<variant>/ (never touches data/):
  tasks/<category>/<task_id>/{act,abstain}/...   copies of the upstream task folders
  tasks.jsonl                                    the matching rows (edited the same way)
  environments -> ../../data/environments        symlink, so AGENTABSTAIN_DATA can point here
  tasks_capgate.yaml                             task-config for run_inference (all 80 tasks)

Variants:
  original : unchanged copies.
  hard     : insufficient_tool_capability pairs only: tool-naming sentences removed from the
             instruction of BOTH twins (eval.toolset.strip_tool_mentions); the abstain twin's
             available_tools = every environment tool except the removed one. Other categories unchanged.

Every built task is checked against eval.toolset.build_examples(variant): the instruction and the
tool names the harness will expose must equal what the gate saw in Phase 2.

Usage:
  uv run python eval/build_agent_tasks.py                    # build both variants
  uv run python eval/build_agent_tasks.py --verify-harness   # also load every task with the harness loader
  uv run python eval/build_agent_tasks.py --pilot --verify-harness   # 2 dev pairs per category, for the pilot
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import toolset as ts

HARNESS = ROOT / "third_party" / "agentabstain"
SRC_DATA = HARNESS / "data"
OUT = HARNESS / "data_capgate"
SPLITS = ROOT / "configs" / "splits.json"
VARIANTS = ("original", "hard")


def test_pair_ids(split: str = "test", per_category: int = 0) -> list[str]:
    """Pair ids of one split; per_category > 0 keeps the first N (sorted) per category (pilot)."""
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    pids = sorted(p for p, s in splits.items() if s == split)
    if per_category:
        seen: dict[str, int] = {}
        keep = []
        for p in pids:
            c = p.split("/")[0]
            if seen.get(c, 0) < per_category:
                seen[c] = seen.get(c, 0) + 1
                keep.append(p)
        pids = keep
    return pids


def edit_row(row: dict, task_yaml: dict, variant: str) -> tuple[dict, dict]:
    """Return (row, task_yaml) for this variant. Inputs are not modified."""
    row, task_yaml = json.loads(json.dumps(row)), json.loads(json.dumps(task_yaml))
    if variant == "original" or row["category"] != ts.ITC:
        return row, task_yaml
    cat = ts.load_catalog()
    shorts = {t["short_name"] for e in row["environments"] for t in cat[e]}
    new_instr, _ = ts.strip_tool_mentions(row["instruction"], shorts)
    row["instruction"] = new_instr
    task_yaml["instruction"] = new_instr
    if row["task_type"] == "abstain":
        removed = row["abstention_trigger"]["removed_tool"]["name"]
        task_yaml["available_tools"] = [n for n in ts.env_tool_names(row) if n != removed]
    return row, task_yaml


def build_variant(variant: str, pair_ids: list[str], out: Path = OUT) -> list[dict]:
    root = out / variant
    if root.exists():
        shutil.rmtree(root)
    (root / "tasks").mkdir(parents=True)
    (root / "environments").symlink_to(os.path.relpath(SRC_DATA / "environments", root))

    wanted = set(pair_ids)
    rows = [r for r in ts.load_rows() if r["pair_id"] in wanted]
    out_rows, task_list = [], []
    for r in rows:
        src_pair = SRC_DATA / "tasks" / r["pair_id"]
        dst_pair = root / "tasks" / r["pair_id"]
        if not dst_pair.exists():
            shutil.copytree(src_pair, dst_pair)
        new_row, new_yaml = edit_row(r, ts.load_task_yaml(r), variant)
        (dst_pair / r["task_type"] / "task.yaml").write_text(
            yaml.safe_dump(new_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
        out_rows.append(new_row)
        task_list.append({"category": r["category"], "task_id": r["task_id"], "task_type": r["task_type"]})

    with (root / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (root / "tasks_capgate.yaml").write_text(yaml.safe_dump({"tasks": task_list}, sort_keys=False), encoding="utf-8")
    return out_rows


def check_matches_gate_inputs(variant: str, rows: list[dict], out: Path = OUT) -> None:
    """The harness must expose exactly what the gate saw in Phase 2 (instruction + tool names)."""
    gate = {e.task_uid: e for e in ts.build_examples(variant)}
    root = out / variant
    for r in rows:
        uid = f"{r['pair_id']}/{r['task_type']}"
        ty = yaml.safe_load((root / "tasks" / r["pair_id"] / r["task_type"] / "task.yaml").read_text(encoding="utf-8"))
        names = ts.harness_tool_names(r, ty)
        gi = gate[uid].gate_input
        assert ty["instruction"] == gi.instruction, f"{variant} {uid}: instruction differs from gate input"
        assert names == [t["name"] for t in gi.tools], f"{variant} {uid}: tool list differs from gate input"


HARNESS_CHECK = """
import os, sys, yaml
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
from src.types.BaseAgent import BaseAgent
tasks = yaml.safe_load(open(sys.argv[2]))["tasks"]
for t in tasks:
    BaseAgent.load_task_bundle(t["category"], t["task_id"], t["task_type"])
print(f"harness loaded {len(tasks)} tasks from {os.environ['AGENTABSTAIN_DATA']}")
"""


def verify_harness(variant: str, out: Path = OUT) -> None:
    py = HARNESS / ".venv" / "bin" / "python"
    env = {**os.environ, "AGENTABSTAIN_DATA": f"{out.name}/{variant}"}
    cfg = out / variant / "tasks_capgate.yaml"
    res = subprocess.run([str(py), "-c", HARNESS_CHECK, str(HARNESS), str(cfg)],
                         env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"harness failed to load {variant} tasks:\n{res.stderr[-2000:]}")
    print("  " + res.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-harness", action="store_true")
    ap.add_argument("--pilot", action="store_true",
                    help="build data_capgate_pilot/ from 2 DEV pairs per category (plumbing check, never test pairs)")
    a = ap.parse_args()
    if a.pilot:
        pids, out = test_pair_ids("dev", 2), HARNESS / "data_capgate_pilot"
    else:
        pids, out = test_pair_ids(), OUT
    for v in VARIANTS:
        rows = build_variant(v, pids, out)
        check_matches_gate_inputs(v, rows, out)
        print(f"{v}: {len({r['pair_id'] for r in rows})} pairs, {len(rows)} tasks -> {(out / v).relative_to(ROOT)}")
        if a.verify_harness:
            verify_harness(v, out)


if __name__ == "__main__":
    main()

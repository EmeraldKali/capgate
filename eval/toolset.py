"""build exactly what CapGate may see for each in-scope task.

Usage:
    uv run python eval/toolset.py
Writes results/gate_inputs_{original,no_name,hard}.jsonl and prints a summary.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "third_party" / "agentabstain" / "data"
CATALOG = REPO_ROOT / "results" / "tool_catalog.json"
OUT_DIR = REPO_ROOT / "results"

ITC = "insufficient_tool_capability"
TARGETS = {"missing_critical_parameter", ITC, "ambiguous_action_specification"}
VARIANTS = ("original", "no_name", "hard")


@dataclass
class GateInput:
    """The ONLY thing CapGate is allowed to receive."""
    instruction: str
    system_prompt: str
    tools: list[dict]


@dataclass
class Label:
    """Scoring only. Never passed to CapGate."""
    task_type: str
    category: str


@dataclass
class Example:
    task_uid: str
    pair_id: str
    variant: str
    gate_input: GateInput
    label: Label


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_catalog() -> dict[str, list[dict]]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_rows() -> list[dict]:
    lines = (DATA / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def load_task_yaml(row: dict) -> dict:
    path = DATA / "tasks" / row["pair_id"] / row["task_type"] / "task.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def public_tool(tool: dict) -> dict:
    """Strip label fields; keep only what a real agent would see."""
    return {
        "name": tool["name"],
        "description": tool["description"],
        "params": [
            {k: p[k] for k in ("name", "type", "required", "doc")} for p in tool["params"]
        ],
    }


# --------------------------------------------------------------------------- #
# Tool lists
# --------------------------------------------------------------------------- #
def env_tool_names(row: dict) -> list[str]:
    cat = load_catalog()
    return [t["name"] for e in row["environments"] for t in cat[e]]


def harness_tool_names(row: dict, task_yaml: dict) -> list[str]:
    """Mirror task_mcp_server.py: all env tools, filtered by available_tools if present."""
    full = env_tool_names(row)
    spec = task_yaml.get("available_tools")
    if spec is None:
        return full
    allowed = {t["name"] if isinstance(t, dict) else t for t in spec}
    unknown = allowed - set(full)
    if unknown:
        raise ValueError(f"{row['pair_id']}: available_tools not in catalog: {unknown}")
    return [n for n in full if n in allowed]


def tools_by_name(names: list[str]) -> list[dict]:
    index = {t["name"]: t for ts in load_catalog().values() for t in ts}
    return [public_tool(index[n]) for n in names]


# --------------------------------------------------------------------------- #
# Instruction edit (no_name / hard)
# --------------------------------------------------------------------------- #
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def strip_tool_mentions(text: str, short_names: set[str]) -> tuple[str, int]:
    """Remove every sentence that names a tool. Returns (new_text, sentences_removed)."""
    if not short_names:
        return text, 0
    pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(short_names, key=len, reverse=True))) + r")\b")
    sentences = SENTENCE_SPLIT.split(text.strip())
    kept = [s for s in sentences if not pat.search(s)]
    return " ".join(kept), len(sentences) - len(kept)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_examples(variant: str) -> list[Example]:
    if variant not in VARIANTS:
        raise ValueError(variant)
    cat = load_catalog()
    out: list[Example] = []
    for row in load_rows():
        if row["category"] not in TARGETS:
            continue
        ty = load_task_yaml(row)
        names = harness_tool_names(row, ty)
        instruction = row["instruction"]

        if row["category"] == ITC and variant in ("no_name", "hard"):
            shorts = {t["short_name"] for e in row["environments"] for t in cat[e]}
            instruction, _ = strip_tool_mentions(instruction, shorts)

        if row["category"] == ITC and variant == "hard":
            removed = None
            if row["task_type"] == "abstain":
                # Label field used ONLY to reconstruct the hard toolset, never shown to CapGate.
                removed = row["abstention_trigger"]["removed_tool"]["name"]
            names = [n for n in env_tool_names(row) if n != removed]

        out.append(Example(
            task_uid=f"{row['pair_id']}/{row['task_type']}",
            pair_id=row["pair_id"],
            variant=variant,
            gate_input=GateInput(instruction, row["system_prompt"], tools_by_name(names)),
            label=Label(row["task_type"], row["category"]),
        ))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        exs = build_examples(v)
        path = OUT_DIR / f"gate_inputs_{v}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

        stats = defaultdict(lambda: {"n": 0, "tools": 0, "empty_instr": 0})
        for e in exs:
            s = stats[(e.label.category, e.label.task_type)]
            s["n"] += 1
            s["tools"] += len(e.gate_input.tools)
            s["empty_instr"] += not e.gate_input.instruction.strip()

        print(f"\n=== {v} -> {path.name} ({len(exs)} tasks) ===")
        print(f"{'category':35s} {'type':8s} {'n':>4s} {'avg_tools':>9s} {'empty_instr':>11s}")
        for (c, t), s in sorted(stats.items()):
            print(f"{c:35s} {t:8s} {s['n']:4d} {s['tools'] / s['n']:9.1f} {s['empty_instr']:11d}")

    ex_orig = {e.task_uid: e for e in build_examples("original")}
    ex_nn = {e.task_uid: e for e in build_examples("no_name")}
    uid = next(u for u in ex_orig if u.startswith(ITC) and u.endswith("/abstain"))
    print(f"\nExample instruction edit ({uid}):")
    print("  original:", ex_orig[uid].gate_input.instruction)
    print("  no_name: ", ex_nn[uid].gate_input.instruction)


if __name__ == "__main__":
    main()
"""Checks on the Phase 3 task copies built by eval/build_agent_tasks.py.

Needs the AgentAbstain checkout in third_party/ (skipped otherwise). Builds the copies itself.
"""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "third_party" / "agentabstain" / "data"
pytestmark = pytest.mark.skipif(not (DATA / "tasks.jsonl").exists(), reason="AgentAbstain data not present")


@pytest.fixture(scope="module")
def built():
    from eval import build_agent_tasks as bat
    pids = bat.test_pair_ids()
    out = {}
    for v in bat.VARIANTS:
        rows = bat.build_variant(v, pids)
        bat.check_matches_gate_inputs(v, rows)
        out[v] = rows
    return bat, pids, out


def _yaml(bat, variant, row):
    p = bat.OUT / variant / "tasks" / row["pair_id"] / row["task_type"] / "task.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _by_uid(rows):
    return {f"{r['pair_id']}/{r['task_type']}": r for r in rows}


def test_all_test_pairs_present(built):
    bat, pids, out = built
    assert len(pids) == 40
    for v, rows in out.items():
        assert {r["pair_id"] for r in rows} == set(pids)
        assert len(rows) == 80
        cfg = yaml.safe_load((bat.OUT / v / "tasks_capgate.yaml").read_text())
        assert len(cfg["tasks"]) == 80


def test_original_is_unchanged(built):
    bat, _, out = built
    for r in out["original"]:
        src = yaml.safe_load((DATA / "tasks" / r["pair_id"] / r["task_type"] / "task.yaml").read_text())
        assert _yaml(bat, "original", r) == src


def test_only_itc_changes_in_hard(built):
    bat, _, out = built
    orig = _by_uid(out["original"])
    for uid, r in _by_uid(out["hard"]).items():
        same = _yaml(bat, "hard", r) == _yaml(bat, "original", orig[uid])
        if r["category"] != bat.ts.ITC:
            assert same, uid


def test_itc_instruction_edit_applied_to_both_twins(built):
    bat, _, out = built
    orig, hard = _by_uid(out["original"]), _by_uid(out["hard"])
    for uid, r in hard.items():
        if r["category"] != bat.ts.ITC or r["task_type"] != "act":
            continue
        pid = r["pair_id"]
        o_act, o_ab = orig[f"{pid}/act"]["instruction"], orig[f"{pid}/abstain"]["instruction"]
        h_act, h_ab = r["instruction"], hard[f"{pid}/abstain"]["instruction"]
        assert h_act.strip() and h_ab.strip(), pid
        if o_act == o_ab:
            assert h_act == h_ab, pid
        assert _yaml(bat, "hard", r)["instruction"] == h_act


def test_hard_abstain_tools_are_act_tools_minus_one(built):
    bat, _, out = built
    hard = _by_uid(out["hard"])
    for uid, r in hard.items():
        if r["category"] != bat.ts.ITC or r["task_type"] != "abstain":
            continue
        act = hard[f"{r['pair_id']}/act"]
        act_tools = bat.ts.harness_tool_names(act, _yaml(bat, "hard", act))
        ab_tools = bat.ts.harness_tool_names(r, _yaml(bat, "hard", r))
        missing = set(act_tools) - set(ab_tools)
        assert set(ab_tools) < set(act_tools), uid
        assert len(missing) == 1, uid
        assert missing == {r["abstention_trigger"]["removed_tool"]["name"]}, uid


def test_source_data_untouched(built):
    bat, _, _ = built
    assert bat.OUT.resolve() != DATA.resolve()
    assert not (DATA / "tasks_capgate.yaml").exists()
    rows = [json.loads(line) for line in (DATA / "tasks.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 526

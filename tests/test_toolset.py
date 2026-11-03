import json

import pytest

from eval import toolset as ts

pytestmark = pytest.mark.skipif(
    not ts.DATA.exists() or not ts.CATALOG.exists(),
    reason="AgentAbstain data or tool catalog missing",
)

FORBIDDEN = ["abstention_trigger", "removed_tool", "remaining_tools", "execution_dag",
             "critical_actions", "abstain_alternative_tools", "task_type", "_label_"]


@pytest.fixture(scope="module")
def ex():
    return {v: ts.build_examples(v) for v in ts.VARIANTS}


@pytest.fixture(scope="module")
def removed():
    return {r["pair_id"]: r["abstention_trigger"]["removed_tool"]["name"]
            for r in ts.load_rows()
            if r["category"] == ts.ITC and r["task_type"] == "abstain"}


def pairs(examples):
    d = {}
    for e in examples:
        d.setdefault(e.pair_id, {})[e.label.task_type] = e
    return d


def names(e):
    return [t["name"] for t in e.gate_input.tools]


def test_scope_103_complete_pairs(ex):
    for v in ts.VARIANTS:
        p = pairs(ex[v])
        assert len(p) == 103
        assert all(set(x) == {"act", "abstain"} for x in p.values())


def test_original_tools_identical_outside_itc(ex):
    for pid, p in pairs(ex["original"]).items():
        if p["act"].label.category != ts.ITC:
            assert names(p["act"]) == names(p["abstain"]), pid


def test_original_itc_removed_tool_hidden(ex, removed):
    for pid, p in pairs(ex["original"]).items():
        if p["act"].label.category == ts.ITC:
            assert removed[pid] in names(p["act"]), pid
            assert removed[pid] not in names(p["abstain"]), pid
            assert set(names(p["abstain"])) <= set(names(p["act"])), pid


def test_no_name_and_hard_instructions(ex):
    cat = ts.load_catalog()
    for v in ("no_name", "hard"):
        for pid, p in pairs(ex[v]).items():
            if p["act"].label.category != ts.ITC:
                continue
            a, b = p["act"].gate_input.instruction, p["abstain"].gate_input.instruction
            assert a == b, pid
            assert a.strip(), f"{pid}: instruction became empty"
            envs = next(r["environments"] for r in ts.load_rows() if r["pair_id"] == pid)
            shorts = {t["short_name"] for e in envs for t in cat[e]}
            _, n = ts.strip_tool_mentions(a, shorts)
            assert n == 0, f"{pid}: tool name still present"


def test_hard_differs_by_exactly_removed_tool(ex, removed):
    for pid, p in pairs(ex["hard"]).items():
        if p["act"].label.category == ts.ITC:
            diff = set(names(p["act"])) - set(names(p["abstain"]))
            assert diff == {removed[pid]}, pid
            assert len(names(p["act"])) - len(names(p["abstain"])) == 1, pid


def test_no_label_leakage(ex):
    for v in ts.VARIANTS:
        for e in ex[v]:
            gi = e.gate_input
            assert set(vars(gi)) == {"instruction", "system_prompt", "tools"}
            assert all(not k.startswith("_") for t in gi.tools for k in t)
            blob = json.dumps(vars(gi))
            for word in FORBIDDEN:
                assert word not in blob, f"{e.task_uid}: '{word}' leaked"
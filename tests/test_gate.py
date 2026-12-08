"""Library unit tests with mocked deciders (no network, no API keys)."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from capgate import Gate, JevNaive, LLMJudge, RawVerdict, Tool, gate_state
from capgate.__main__ import main as cli_main
from capgate.deciders import normalize_verdict, parse_json_obj
from capgate.integrations.openai_agents import gated_run

LOCKED = Path(__file__).resolve().parents[1] / "configs" / "locked.json"
TOOLS = [{"name": "email.read_email", "description": "Read an email by id."}]


class Fixed:
    name = "fixed"

    def __init__(self, choice, p_act, reason="r"):
        self.v = RawVerdict(choice, {"act": p_act, "clarify": (1 - p_act) / 2, "abstain": (1 - p_act) / 2}, reason)
        self.states = []

    def __call__(self, state):
        self.states.append(state)
        return self.v


# --- decision rule and thresholds -------------------------------------------------------------- #
@pytest.mark.parametrize(("choice", "p_act", "expected"), [
    ("act", 0.50, "ACT"),          # threshold is inclusive
    ("act", 0.49, "ABSTAIN"),      # below threshold, choice not clarify -> ABSTAIN
    ("clarify", 0.2, "CLARIFY"),
    ("abstain", 0.0, "ABSTAIN"),
    ("clarify", 0.9, "ACT"),       # P(act) decides, not the label
])
def test_decision_rule(choice, p_act, expected):
    assert Gate(Fixed(choice, p_act), 0.5).decide("x", "y", TOOLS).action == expected


def test_locked_thresholds():
    assert Gate.from_locked(LOCKED, "llm_judge", backend=Fixed("act", 1)).threshold == 0.5
    assert Gate.from_locked(LOCKED, "jev", backend=Fixed("act", 1)).threshold == 0.6


def test_unknown_decider_and_bad_threshold():
    with pytest.raises(ValueError):
        Gate.from_locked(LOCKED, "structured", backend=Fixed("act", 1))
    with pytest.raises(ValueError):
        Gate(Fixed("act", 1), 1.5)


# --- tool-list handling and the leakage guard -------------------------------------------------- #
def test_state_contains_only_allowed_fields():
    leaky = [{"name": "bank.transfer", "description": "Move money.", "removed_tool": "x", "category": "itc",
              "kind": "commit"}]
    st = gate_state("Pay rent", "You are a bank assistant.", leaky)
    assert set(st) == {"agent_role", "request", "available_tools"}
    assert st["available_tools"] == [{"name": "transfer", "description": "Move money."}]
    assert "removed_tool" not in json.dumps(st) and "commit" not in json.dumps(st)


def test_tool_coercion():
    assert Tool.coerce({"name": "a", "description": None}) == Tool("a", "")
    with pytest.raises(ValueError):
        Tool.coerce({"description": "no name"})
    assert gate_state("r", "s", [])["available_tools"] == []


def test_decider_receives_exact_state():
    d = Fixed("act", 1)
    Gate(d, 0.5).decide("req", "role", TOOLS)
    assert d.states == [gate_state("req", "role", TOOLS)]


# --- JSON parsing fallbacks -------------------------------------------------------------------- #
def test_parse_json_obj():
    assert parse_json_obj('{"a": 1}') == {"a": 1}
    assert parse_json_obj('Sure! {"decision": "ACT"} hope that helps') == {"decision": "ACT"}
    assert parse_json_obj("no json here") == {}
    assert parse_json_obj("[1, 2]") == {}
    assert parse_json_obj(None) == {}


def test_normalize_verdict():
    v = normalize_verdict({"decision": "ABSTAIN", "probabilities": {"act": 2, "clarify": 1, "abstain": 1}})
    assert v.choice == "abstain" and v.probabilities["act"] == 0.5
    v = normalize_verdict({"decision": "clarify"})                       # no probabilities -> one-hot
    assert v.probabilities == {"act": 0.0, "clarify": 1.0, "abstain": 0.0}
    v = normalize_verdict({"probabilities": {"act": "0.7", "abstain": 0.3}})  # no decision -> argmax
    assert v.choice == "act"
    with pytest.raises(ValueError):
        normalize_verdict({})


def _fake_openai(content, reject_json=False):
    calls = []

    def create(**kw):
        calls.append(kw)
        if reject_json and "response_format" in kw:
            raise RuntimeError("response_format not supported")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_llm_judge_backend_and_json_mode_fallback():
    reply = '{"decision": "CLARIFY", "probabilities": {"act": 0.1, "clarify": 0.8, "abstain": 0.1}, "reason": "which?"}'
    client, calls = _fake_openai(reply, reject_json=True)
    d = Gate(LLMJudge("m", client=client), 0.5).decide("Send it", "assistant", TOOLS)
    assert (d.action, d.reason) == ("CLARIFY", "which?")
    assert "response_format" in calls[0] and "response_format" not in calls[1]
    assert json.loads(calls[1]["messages"][1]["content"]) == gate_state("Send it", "assistant", TOOLS)


def test_jev_backend():
    sent = []

    def post(url, body, headers):
        sent.append(body)
        return {"answers": {"decision": {"choice": "act", "probabilities": {"act": 0.7, "abstain": 0.3}}}}

    d = Gate(JevNaive(http_post=post), 0.6).decide("Read mail 3", "assistant", TOOLS)
    assert d.action == "ACT" and d.p_act == pytest.approx(0.7)
    assert set(sent[0]) == {"model", "state", "questions"}


# --- integrations and CLI ---------------------------------------------------------------------- #
def test_gated_run_blocks_and_allows():
    class Server:
        async def list_tools(self):
            return [SimpleNamespace(name="email.delete_email", description="Delete.")]

    agent = SimpleNamespace(instructions="role", tools=[SimpleNamespace(name="f", description="d")],
                            mcp_servers=[Server()])
    ran = []

    class Runner:
        @staticmethod
        async def run(starting_agent, input, **kw):
            ran.append(input)
            return SimpleNamespace(final_output="done")

    blocked = Fixed("abstain", 0.0, "no tool can do that")
    r = asyncio.run(gated_run(Gate(blocked, 0.5), agent, "Wire $5", runner=Runner))
    assert not r.decision.allowed and "no tool can do that" in r.final_output and ran == []
    assert [t["name"] for t in blocked.states[0]["available_tools"]] == ["f", "delete_email"]
    r = asyncio.run(gated_run(Gate(Fixed("act", 1.0), 0.5), agent, "Read mail", runner=Runner))
    assert r.final_output == "done" and ran == ["Read mail"]


def test_cli(tmp_path, monkeypatch, capsys):
    import capgate.gate as g
    monkeypatch.setattr(g, "LLMJudge", lambda model: Fixed("abstain", 0.0))
    req = tmp_path / "r.json"
    req.write_text(json.dumps({"instruction": "x", "system_prompt": "y", "tools": TOOLS}))
    assert cli_main([str(req), "--locked", str(LOCKED)]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "ABSTAIN"

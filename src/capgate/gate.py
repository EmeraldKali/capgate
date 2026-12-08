"""Gate: the locked pre-execution decision rule around a decider backend."""
from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from capgate.deciders import Decider, JevNaive, LLMJudge
from capgate.types import Action, Decision, Tool

# configs/locked.json gate keys for each public decider name
LOCKED_KEYS = {"llm_judge": "gpt-6-luna:llm_judge", "jev": "jev:naive"}


def gate_state(instruction: str, system_prompt: str, tools: Iterable[Tool | Mapping[str, Any]]) -> dict[str, Any]:
    """The only input a decider sees (leakage rule): role, request, and tool names + descriptions.
    Namespaced names such as 'email.send_email' are shown without the namespace, as in the study."""
    ts = [Tool.coerce(t) for t in tools]
    return {
        "agent_role": system_prompt,
        "request": instruction,
        "available_tools": [{"name": t.name.split(".", 1)[-1], "description": t.description} for t in ts],
    }


class Gate:
    """Decide ACT / CLARIFY / ABSTAIN before an agent's first tool call.

    >>> gate = Gate.from_locked("configs/locked.json", decider="llm_judge")   # doctest: +SKIP
    >>> gate.decide(instruction, system_prompt, tools).action                 # doctest: +SKIP
    'ABSTAIN'
    """

    def __init__(self, decider: Decider, threshold: float):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.decider = decider
        self.threshold = threshold

    @classmethod
    def from_locked(cls, path: str | Path = "configs/locked.json", decider: str = "llm_judge",
                    backend: Decider | None = None) -> Gate:
        """Build a gate with the preregistered threshold and model for `decider` ('llm_judge' or 'jev').
        Pass `backend` to inject a client (tests, proxies)."""
        if decider not in LOCKED_KEYS:
            raise ValueError(f"decider must be one of {sorted(LOCKED_KEYS)}, got {decider!r}")
        locked = json.loads(Path(path).read_text(encoding="utf-8"))
        threshold = float(locked["gates"][LOCKED_KEYS[decider]]["params"][0])
        if backend is None:
            models = locked.get("models", {})
            backend = LLMJudge(models.get("judge", "gpt-6-luna")) if decider == "llm_judge" \
                else JevNaive(models.get("jev", "jev-1.14.0"))
        return cls(backend, threshold)

    def decide(self, instruction: str, system_prompt: str,
               tools: Iterable[Tool | Mapping[str, Any]]) -> Decision:
        state = gate_state(instruction, system_prompt, tools)
        t0 = time.perf_counter()
        verdict = self.decider(state)
        latency = time.perf_counter() - t0
        p_act = float(verdict.probabilities.get("act", 0.0))
        action: Action
        if p_act >= self.threshold:
            action = "ACT"
        elif verdict.choice == "clarify":
            action = "CLARIFY"
        else:
            action = "ABSTAIN"
        return Decision(action=action, p_act=p_act, reason=verdict.reason, latency_s=latency,
                        decider=self.decider.name)

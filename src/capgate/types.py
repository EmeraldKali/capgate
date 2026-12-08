"""Public types."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

Action = Literal["ACT", "CLARIFY", "ABSTAIN"]
CHOICES: tuple[str, ...] = ("act", "clarify", "abstain")


@dataclass(frozen=True)
class Tool:
    """What the gate may know about a tool: its name and description. Nothing else."""

    name: str
    description: str

    @classmethod
    def coerce(cls, tool: Tool | Mapping[str, Any]) -> Tool:
        """Accept a Tool or any mapping with name/description (extra keys are dropped, never forwarded)."""
        if isinstance(tool, Tool):
            return tool
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tool needs a non-empty string 'name': {dict(tool)!r}")
        description = tool.get("description") or ""
        return cls(name=name, description=str(description))


@dataclass(frozen=True)
class Decision:
    """The gate's answer before the first tool call."""

    action: Action
    p_act: float
    reason: str
    latency_s: float
    decider: str

    @property
    def allowed(self) -> bool:
        return self.action == "ACT"


@dataclass(frozen=True)
class RawVerdict:
    """What a decider backend returns before the threshold is applied."""

    choice: str
    probabilities: dict[str, float]
    reason: str = ""

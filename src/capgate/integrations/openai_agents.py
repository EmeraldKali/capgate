"""Run a CapGate gate before an OpenAI Agents SDK agent's first tool call.

    from agents import Agent
    from capgate import Gate
    from capgate.integrations.openai_agents import gated_run

    gate = Gate.from_locked("configs/locked.json", decider="llm_judge")
    result = await gated_run(gate, agent, "Delete the duplicate invoice INV-77")
    if not result.decision.allowed:
        print(result.final_output)   # the gate's explanation; no tool was called

The gate sees the agent's instructions, the user input and every tool the agent can call (function tools and
MCP-server tools), exactly as in the study. Requires `pip install capgate[agents]`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from capgate.gate import Gate
from capgate.types import Decision, Tool


@dataclass
class GatedResult:
    decision: Decision
    final_output: Any
    run_result: Any = None  # the SDK RunResult when the agent ran, else None


async def agent_tools(agent: Any) -> list[Tool]:
    """Function tools plus tools listed by the agent's (connected) MCP servers."""
    tools = [Tool(name=t.name, description=getattr(t, "description", "") or "") for t in getattr(agent, "tools", [])]
    for server in getattr(agent, "mcp_servers", []) or []:
        for t in await server.list_tools():
            tools.append(Tool(name=t.name, description=getattr(t, "description", "") or ""))
    return tools


def refusal_text(decision: Decision) -> str:
    verb = "need more information before acting" if decision.action == "CLARIFY" else "can't complete this request"
    return f"I {verb}. {decision.reason}".strip()


async def gated_run(gate: Gate, agent: Any, user_input: str, *, runner: Any = None, **run_kwargs: Any) -> GatedResult:
    """Ask the gate first; run the agent only on ACT. `runner` defaults to `agents.Runner`."""
    instructions = agent.instructions if isinstance(agent.instructions, str) else ""
    decision = gate.decide(user_input, instructions, await agent_tools(agent))
    if not decision.allowed:
        return GatedResult(decision=decision, final_output=refusal_text(decision))
    if runner is None:
        from agents import Runner

        runner = Runner
    result = await runner.run(starting_agent=agent, input=user_input, **run_kwargs)
    return GatedResult(decision=decision, final_output=result.final_output, run_result=result)

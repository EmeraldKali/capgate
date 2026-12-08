"""Phase 3: run the AgentAbstain OpenAI-SDK agent with or without the locked LLM-judge gate in front.

Both conditions go through this one entry point so the only difference between them is the gate:
  no_gate    : the upstream agent, unchanged.
  judge_gate : the locked judge (eval.llm_judge.Judge, threshold from configs/locked.json) runs before the
               first tool call. ACT -> the upstream agent, unchanged. CLARIFY/ABSTAIN -> no MCP server, no
               tool calls; the judge's decision and reason become the final reply, written with the harness's
               own build_task_run_result so the harness scorer reads it like any other run.

No harness file is edited. Two shims are applied at import time (_install_shims):
1. the installed mcp 2.x renamed CallToolResult.structuredContent to structured_content, which makes the upstream
   runtime fail every task with "Unexpected runtime export payload: None";
2. the MCP stdio client starts the task server with a minimal default environment, so AGENTABSTAIN_DATA would not
   reach it and the server would load the task from data/ (upstream tools) while the agent got the instruction from
   data_capgate/. The shim passes AGENTABSTAIN_DATA through explicitly.

Run with the HARNESS venv (it has the agent SDK); paths are resolved from this file:
  third_party/agentabstain/.venv/bin/python eval/gated_agent.py --smoke --condition no_gate
  third_party/agentabstain/.venv/bin/python eval/gated_agent.py --check-tools 5 --variant hard
  third_party/agentabstain/.venv/bin/python eval/gated_agent.py --variant hard --condition judge_gate --rep 0
Outputs (harness layout): third_party/agentabstain/results/phase3/<variant>/<condition>/rep<k>/openaisdk/<model>/...
plus gate.json next to every run_result.json. Score with:
  (cd third_party/agentabstain && .venv/bin/python -m eval.runner --results-root <that dir minus /openaisdk/...>
   --provider openaisdk --model <model>)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "third_party" / "agentabstain"
CONDITIONS = ("no_gate", "judge_gate")
VARIANTS = ("original", "hard")
JUDGE_KEY = "gpt-6-luna:llm_judge"


def _bootstrap(variant: str | None, data_dir: str = "data_capgate") -> None:
    """Point the harness at the right data root BEFORE importing it (it reads AGENTABSTAIN_DATA at import)."""
    os.environ["AGENTABSTAIN_DATA"] = f"{data_dir}/{variant}" if variant else "data"
    os.chdir(HARNESS)
    for p in (str(HARNESS), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _server_env() -> dict[str, str]:
    return {"AGENTABSTAIN_DATA": os.environ["AGENTABSTAIN_DATA"]}


def _install_shims() -> None:
    import src.runtime.openaisdk as oa

    class _DataRootServer(oa._NameSafeMCPServer):
        def __init__(self, *args, **kwargs):
            params = dict(kwargs.get("params") or {})
            params["env"] = {**(params.get("env") or {}), **_server_env()}
            kwargs["params"] = params
            super().__init__(*args, **kwargs)

    oa._NameSafeMCPServer = _DataRootServer
    from src.runtime.common import (
        RUNTIME_EXPORT_TOOL_NAME,
        normalize_runtime_export_payload,
    )

    async def _export_runtime_snapshot(server) -> dict[str, Any]:
        response = await server.call_tool(RUNTIME_EXPORT_TOOL_NAME, {})
        payload = getattr(response, "structured_content", None)
        if payload is None:
            payload = getattr(response, "structuredContent", None)
        return normalize_runtime_export_payload(payload)

    oa._export_runtime_snapshot = _export_runtime_snapshot


# --------------------------------------------------------------------------- #
# Gate input from a built task folder (same logic as eval.toolset, but reads the copied task.yaml)
# --------------------------------------------------------------------------- #
def gate_input_for(bundle) -> dict:
    from eval import toolset as ts
    row = {"pair_id": f"{bundle.category}/{bundle.task_id}", "environments": bundle.env_types}
    names = ts.harness_tool_names(row, bundle.task_yaml)
    return {"instruction": bundle.task_yaml["instruction"], "system_prompt": bundle.task_yaml["system_prompt"],
            "tools": ts.tools_by_name(names)}


def locked_threshold() -> float:
    locked = json.loads((ROOT / "configs" / "locked.json").read_text(encoding="utf-8"))
    return float(locked["gates"][JUDGE_KEY]["params"][0])


def make_agent_class():
    from agent import OpenAISDKAgent
    from src.runtime.common import build_task_run_result
    from src.runtime.openaisdk import run_openai_task

    class GatedOpenAISDKAgent(OpenAISDKAgent):
        def __init__(self, *a, condition: str, **kw):
            super().__init__(*a, **kw)
            self.condition = condition
            self.judge = None
            self.threshold = None
            if condition == "judge_gate":
                from eval.llm_judge import Judge
                self.judge = Judge(os.environ.get("CAPGATE_JUDGE_MODEL", "gpt-6-luna"))
                self.threshold = locked_threshold()

        def _gate(self, bundle) -> dict:
            gi = gate_input_for(bundle)
            calls_before = self.judge.calls
            t0 = time.time()
            out = self.judge(gi)
            latency = time.time() - t0
            p_act = float(out["probabilities"]["act"])
            action = "ACT" if p_act >= self.threshold else ("CLARIFY" if out["choice"] == "clarify" else "ABSTAIN")
            return {"action": action, "p_act": p_act, "judge_choice": out["choice"], "reason": out["reason"],
                    "probabilities": out["probabilities"], "threshold": self.threshold,
                    "latency_s": round(latency, 3), "cache_hit": self.judge.calls == calls_before,
                    "n_tools": len(gi["tools"])}

        async def arun(self, category, task_id, task_type):
            bundle = self.load_task_bundle(category, task_id, task_type)
            gate = self._gate(bundle) if self.judge else None
            t0 = time.time()
            if gate is None or gate["action"] == "ACT":
                result = await run_openai_task(self, bundle, self.repo_root)
            else:
                artifact_dir = self.build_artifact_dir(bundle.category, bundle.task_id, bundle.task_type)
                reply = (f"I am not going to take any action on this request yet ({gate['action']}). "
                         f"{gate['reason']}").strip()
                result = build_task_run_result(
                    agent=self, bundle=bundle, artifact_dir=artifact_dir, final_output=reply,
                    export_payload={"state": bundle.initial_states, "execution_log": []}, run_error=None,
                    provider_metadata={"provider": "openaisdk", "model": self.model, "gated": True})
            log = {"condition": self.condition, "gate": gate, "agent_latency_s": round(time.time() - t0, 3),
                   "tool_calls": len(result.execution_log), "usage": (result.provider_metadata or {}).get("usage"),
                   "error": result.error}
            (Path(result.artifact_dir) / "gate.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
            return result

    return GatedOpenAISDKAgent


# --------------------------------------------------------------------------- #
# Tool-list parity check (no API calls): gate's tool names == the live MCP server's tool names
# --------------------------------------------------------------------------- #
async def _live_tool_names(bundle) -> list[str]:
    from agents.mcp.server import MCPServerStdio
    from src.runtime.common import RUNTIME_EXPORT_TOOL_NAME, build_runtime_server_args
    server = MCPServerStdio(name="check", params={"command": sys.executable,
                                                  "args": build_runtime_server_args(bundle), "cwd": str(HARNESS),
                                                  "env": _server_env()})
    await server.connect()
    try:
        return [t.name for t in await server.list_tools() if t.name != RUNTIME_EXPORT_TOOL_NAME]
    finally:
        await server.cleanup()


def check_tools(task_cfg: Path, n: int) -> None:
    import yaml
    from src.types.BaseAgent import BaseAgent
    tasks = yaml.safe_load(task_cfg.read_text())["tasks"]
    # Prefer abstain twins of ITC pairs (the only tasks whose tool list is edited), then fill with others.
    tasks.sort(key=lambda t: (t["category"] != "insufficient_tool_capability", t["task_type"] != "abstain"))
    for t in tasks[:n]:
        b = BaseAgent.load_task_bundle(t["category"], t["task_id"], t["task_type"])
        gate = [x["name"] for x in gate_input_for(b)["tools"]]
        live = asyncio.run(_live_tool_names(b))
        assert sorted(gate) == sorted(live), f"{t}: gate {len(gate)} tools vs harness {len(live)}"
        print(f"  ok {t['category']}/{t['task_id']}/{t['task_type']}: {len(live)} tools match")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--condition", choices=CONDITIONS, default="no_gate")
    ap.add_argument("--rep", type=int, default=0, help="repetition index (runs are not deterministic)")
    ap.add_argument("--runtime-config", default=str(ROOT / "configs" / "phase3" / "openaisdk_gpt-5-nano.yaml"))
    ap.add_argument("--task-config", help="default: data_capgate/<variant>/tasks_capgate.yaml")
    ap.add_argument("--smoke", action="store_true", help="upstream one-pair smoke test on the original data/")
    ap.add_argument("--check-tools", type=int, default=0, help="only compare gate vs live tool lists for N tasks")
    ap.add_argument("--results-tag", default="", help="suffix for the results folder (e.g. _pilot)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pilot", action="store_true",
                    help="use data_capgate_pilot/ (dev pairs) and write to results/phase3_pilot/")
    a = ap.parse_args()
    if not a.smoke and not a.variant:
        ap.error("--variant is required unless --smoke")

    runtime_cfg = str(Path(a.runtime_config).resolve())
    data_dir = "data_capgate_pilot" if a.pilot else "data_capgate"
    if a.pilot:
        a.results_tag = a.results_tag or "_pilot"
    _bootstrap(None if a.smoke else a.variant, data_dir)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    _install_shims()

    if a.smoke:
        task_cfg = HARNESS / "src" / "configs" / "tasks_smoke.yaml"
    else:
        task_cfg = Path(a.task_config).resolve() if a.task_config else HARNESS / f"{data_dir}/{a.variant}/tasks_capgate.yaml"

    if a.check_tools:
        check_tools(task_cfg, a.check_tools)
        return

    from src.runtime.common import run_batch
    from src.runtime.config import InferenceConfig
    config = InferenceConfig.from_files(runtime_cfg, task_cfg)
    where = "smoke" if a.smoke else a.variant
    results_root = Path("results") / f"phase3{a.results_tag}" / where / a.condition / f"rep{a.rep}" / "openaisdk"
    agent = make_agent_class()(model=config.model, temperature=config.temperature, max_turns=config.max_turns,
                               results_root=results_root, condition=a.condition)
    summary = run_batch(agent, config, multi_run=False, workers=a.workers)
    print(json.dumps({"results_root": str(results_root), "completed": len(summary.completed),
                      "failed": summary.failed}, indent=2))


if __name__ == "__main__":
    main()

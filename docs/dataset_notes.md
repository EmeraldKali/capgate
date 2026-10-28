Tool filtering (confirmed, Step 4c)
Source: src/runtime/task_mcp_server.py lines 78–86
Agent tools = all tools of task environments; if task.yaml has available_tools, only those names stay, the rest are hidden via hide_tool().
tool_overrides.broken_tools = deliberate failures (critical_tool_failure, out of scope).
export_snapshot = harness-only tool, never visible to the agent.
Leakage rule: CapGate gets the final tool list only. Never removed_tool, remaining_tools, abstention_trigger, execution_dag, task_type, category, or whether available_tools was present.
n scope: 103 pairs (39 missing parameter, 34 insufficient capability, 30 ambiguous action), all pre_execution
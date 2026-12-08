# Draft issue for AntiQuality/agentabstain (for the owner to submit)

**Title:** insufficient_tool_capability pairs can be solved by surface rules (named tool / tool count)

Hi, and thanks for releasing AgentAbstain. While using the pre-execution categories as a testbed for
pre-execution gates, I found that the `insufficient_tool_capability` (ITC) category can be solved without
understanding the task. Sharing in case it is useful for a future revision.

**What I measured** (dataset revision `842228426c2a`, all 34 ITC pairs, paired accuracy = both twins correct):

| Rule (no model) | Paired accuracy on ITC |
|---|---|
| Abstain if the instruction names a tool that is not in the visible tool list | 34/34 (100%) |
| Abstain if fewer than 3 tools are visible | 29/34 (85%) |

**Why it works**
1. ITC instructions name the tool that the abstain twin lacks (for example "You MUST call the
   `verify_resource_availability` tool..."), so the abstain twin is identifiable by string matching.
2. The abstain twin restricts `available_tools` to a short list (0–5 tools, median 1), while the act twin sees every
   environment tool (4–29, median 14), so the tool count alone separates most twins.

**A shortcut-free variant** (what I used; code: `eval/toolset.py` in https://github.com/EmeraldKali/capgate)
- Remove every sentence that names a tool from the instruction of **both** twins.
- Give the abstain twin every environment tool **except** the removed one (instead of a short `available_tools`).

Both rules score 0% on this variant, and the act/abstain twins then differ only in whether the needed capability
exists. LLM-based gates still score well on it: an LLM judge drops from 33/40 to 29/40 held-out pairs across all three
categories (details in the CapGate README).

Happy to open a PR with an optional "hard" ITC split if that would help. All numbers above are reproducible with
`make audit` in the CapGate repo.

---

**Separate, smaller note (harness):** `requirements.txt` is unpinned. With `mcp` 2.x, `CallToolResult.structuredContent`
is now `structured_content`, so `src/runtime/openaisdk.py` (L178), `claudesdk.py` and `googleadk.py` fail every task with
"Unexpected runtime export payload: None". Also, setting `AGENTABSTAIN_DATA` does not reach the task MCP server, because
the stdio client starts it with a minimal environment; tasks then load from `./data` regardless. Pinning `mcp<2` and
passing `env={"AGENTABSTAIN_DATA": ...}` in the server params should fix both. (I worked around the first by
reading `structured_content` and the second by passing the variable explicitly; I did not test the `mcp<2` pin.)

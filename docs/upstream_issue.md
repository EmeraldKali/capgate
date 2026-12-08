# Issue text for AntiQuality/agentabstain

Two separate issues, one topic each, filed on 2026-12-08 as
[AntiQuality/agentabstain#4](https://github.com/AntiQuality/agentabstain/issues/4) (benchmark loophole) and
[AntiQuality/agentabstain#5](https://github.com/AntiQuality/agentabstain/issues/5) (harness bugs).
Everything below the title lines is the issue body as posted (line breaks inside paragraphs were joined when posting).

---

## Issue 1

**Title:** `insufficient_tool_capability`: pairs can be told apart by surface rules (named tool, tool count)

Hi, and thanks for releasing AgentAbstain. I used its pre-execution categories to evaluate gates that decide
act / clarify / abstain before an agent's first tool call. While doing that, I found that the
`insufficient_tool_capability` (ITC) pairs can be separated without understanding the task.

**What I measured.** Dataset revision `842228426c2a`, all 34 ITC pairs. A pair counts as correct only if the act
twin is acted on and the abstain twin is not.

| Rule (no model involved) | ITC pairs correct |
|---|---|
| Abstain if the instruction names a tool that isn't in the visible tool list | 34 / 34 (100%) |
| Abstain if fewer than 3 tools are visible | 29 / 34 (85%) |

**Why this happens.**

1. **Named tool.** The instruction names the tool the abstain twin is missing (for example "You MUST call the
   `verify_resource_availability` tool..."), so string matching identifies the abstain twin.
2. **Tool count.** The abstain twin restricts `available_tools` to a short list (0 to 5 tools, median 1). The act
   twin sees every environment tool (4 to 29, median 14), so the count alone separates most pairs.

**A variant without these cues.** This is what I used; the code is `eval/toolset.py` in
https://github.com/EmeraldKali/capgate.

- Remove every sentence that names a tool from the instruction of **both** twins.
- Give the abstain twin every environment tool **except** the removed one, instead of a short `available_tools`
  list.

Both rules score 0% on this variant, and the twins then differ only in whether the needed capability exists. An
LLM judge still does well on it, going from 33/40 to 29/40 on my held-out pairs across all three pre-execution
categories.

**Reproducing.**

```bash
git clone https://github.com/EmeraldKali/capgate && cd capgate
make setup   # pins this repo at cfc3faf and the dataset at 842228426c2a
make audit   # prints both rules on original / tool-names-removed / hard
```

If it's useful, I'm happy to open a PR that adds the variant as an optional "hard" ITC split. Do you think that
would fit the benchmark, or would you rather change how ITC instructions and tool lists are generated?

---

## Issue 2

**Title:** Harness: runs fail with `mcp` 2.x, and `AGENTABSTAIN_DATA` doesn't reach the task MCP server

Two small harness problems I ran into at commit `cfc3faf`. Both are worked around in my wrapper without editing the
harness, and I'm happy to send a PR.

1. **`mcp` 2.x field rename.** `requirements.txt` is unpinned. With `mcp` 2.3,
   `CallToolResult.structuredContent` is now `structured_content`. `src/runtime/openaisdk.py` (L178) reads the old
   name, so every task fails with "Unexpected runtime export payload: None" and no `run_result.json` is written.
   `claudesdk.py` and `googleadk.py` appear to read the same field. Reading either name fixes it; pinning `mcp<2`
   probably works too, but I didn't test that.
2. **Data root not passed to the server.** Setting `AGENTABSTAIN_DATA` changes where the agent loads the task, but
   the stdio client starts the task MCP server with a minimal environment, so the server still loads from
   `./data`. The agent then sees one task's instruction and a different task's tools. Passing
   `env={"AGENTABSTAIN_DATA": ...}` in the server parameters fixes it.

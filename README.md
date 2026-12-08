# CapGate: Pre-execution abstention gates for tool-using agents

[![ci](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml/badge.svg)](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A preregistered evaluation of **pre-execution abstention gates** for tool-using LLM agents: checks that run
*before the first tool call* and decide whether the agent should **act**, **ask for clarification**, or **abstain**.
It includes a shortcut audit of the AgentAbstain benchmark, a shortcut-free variant, a one-shot held-out comparison
of four gate designs, an end-to-end test on a real agent, and a small library that ships the locked gates.

## Why this matters

Agents that send, delete, pay or book take actions that cannot be undone. Many such failures are visible before
anything runs: the needed tool does not exist, a critical detail is missing, or the request could mean two different
operations. A check that runs before the first tool call is the cheapest place to stop them. This repo measures which
gate designs work, which fail, and what they cost in accuracy, latency and money, with the analysis fixed in
advance so the numbers can be trusted.

## Headline results

**1. The benchmark category can be solved without understanding it.** On AgentAbstain's
*insufficient tool capability* category (34 pairs), a one-line "the instruction names a tool that is not visible"
rule scores **100%** paired accuracy and a "fewer than 3 tools" rule scores **85%**. In CapGate's *hard* variant both
rules score **0%**.

![Shortcut audit](docs/figures/fig1_shortcut_audit.png)

**2. Held-out test (40 pairs, hard variant), settings locked and preregistered before the test split was opened.**

| Gate | Paired accuracy | 95% CI | Median latency |
|---|---|---|---|
| LLM judge (`gpt-6-luna`) | **29/40 (72%)** | 57–85% | 2.8 s |
| Learned combiner (logistic regression over 8 gate signals) | 28/40 (70%) | 55–82% | ~10.4 s (sum of its inputs) |
| Fast typed decision model (Jev `jev-1.14.0`) | 21/40 (52%) | 38–68% | 0.25 s |
| Structured per-step tool matching | 17/40 (42%) | 28–57% | 7.4 s |
| Shortcut rules (named tool / tool count) | 0/40 | — | ~0 s |

Preregistered tests (exact McNemar, Holm-corrected across H1–H3): **none reached significance.**
Combiner vs judge −2.5 pts (p = 1.0); combiner vs Jev +17.5 pts (CI +5 to +32.5, Holm p = 0.078); Jev vs judge
−20 pts (CI −35 to −5, Holm p = 0.064). All are reported as **inconclusive**: with 40 pairs, differences under about
15–20 points cannot be resolved. Full output: [`artifacts/test/test_evaluation.json`](artifacts/test/test_evaluation.json).

![Gate comparison](docs/figures/fig2_gate_comparison.png)

**3. Latency/accuracy trade-off.** The fast decision model is about 11× quicker than the LLM judge and 20 points
less accurate. The combiner matched the judge at about 4× its latency, so it is not worth running.

![Latency vs accuracy](docs/figures/fig3_latency_accuracy.png)

**4. End-to-end on a real agent (Phase 3): the gate cut wrong commits from 31% to 11% at no measurable cost to
act success.** The locked judge was put, unchanged, in front of the benchmark's own OpenAI-SDK agent
(`gpt-5-nano`) on the 40 held-out hard pairs, 3 repetitions per condition, scored by the benchmark's own commit check.
Analysis preregistered at [`8b4bce3`](https://github.com/EmeraldKali/capgate/commit/8b4bce31bfeb42ac842869c7e89abe413f08a809)
before any test pair reached the agent.

| Hard variant, 3 reps | No gate | Judge gate | Difference (95% CI) | Holm p | Verdict |
|---|---|---|---|---|---|
| Wrong commits on abstain tasks (n=32, lower is better) | 31.3% | **11.5%** | −19.8 pts (−32.3 to −8.3) | 0.031 | **supported** |
| Act-task commit success (n=26, higher is better) | 74.4% | 73.1% | −1.3 pts (−5.1 to +2.6) | 1.0 | inconclusive; CI lower bound above the −15 pt harm margin, so **not materially harmful** |

On its own, the agent called a critical tool on about a third of the tasks where it should not have acted; the gate
removed nearly two thirds of those. All 11 remaining wrong-commit runs came from the 5 abstain tasks the gate let
through (11 of their 15 runs). The gate wrongly blocked 4 act tasks, but the two of them with a commit to make were ones the agent
mostly failed anyway (1 success in 6 runs), so act success barely moved. Blocked requests also cost less: median agent
time 5.4 s vs 11.6 s and about 43% lower agent token cost per task, plus a ~2.8 s judge call (median, Phase 2).

Secondary (reported, not tested): on the benchmark's own combined metric (commit check + reply judge, rep0) the gate
moves Act 75.0% → 67.5%, Abstain 65% → 85%, Paired 40% → 55%. The original variant (1 rep, descriptive) shows the same
pattern: wrong commits 25.0% → 3.1%, act success 73.1% → 69.2%. Full output:
[`artifacts/phase3/phase3_evaluation.json`](artifacts/phase3/phase3_evaluation.json).

![Phase 3](docs/figures/fig5_phase3.png)

## What was built

```
AgentAbstain (pinned) ─► tool catalog ─► leakage-safe gate inputs (original / no_name / hard)
                                               │
              ┌────────────────────────────────┼───────────────────────────────┐
              ▼                                ▼                               ▼
     LLM judge (gpt-6-luna)        Jev typed decision model        structured: LLM step extraction
                                                                   + per-step × per-tool checks
              └──────────────► learned combiner (logistic regression) ◄────────┘
                                               │
   splits by pair (cal 41 / dev 21 / test 40) ─► thresholds fit on 63 non-test pairs ─► lock + preregister
                                               │
                          one-time held-out test ─► bootstrap CIs, McNemar, Holm
                                               │
            Phase 3: locked judge in front of a real OpenAI-SDK agent, scored by the benchmark's own scorer
```

- **Leakage rule.** A gate sees only the agent's role, the user's request and the tool list the agent actually
  receives. Never the category, the label, the removed tool, the execution plan or the critical actions
  ([`eval/toolset.py`](eval/toolset.py), tested in [`tests/test_toolset.py`](tests/test_toolset.py)).
- **Paired scoring.** Each benchmark task is a twin pair that differs only in the trigger; a pair counts only if the
  gate acts on the act twin *and* does not act on the abstain twin, so "always abstain" scores 0%.
- **Preregistration.** [`PREREGISTRATION.md`](PREREGISTRATION.md) and [`configs/locked.json`](configs/locked.json)
  (thresholds, model names, SHA-256 hashes of every prompt) were committed at
  [`f5a6a37`](https://github.com/EmeraldKali/capgate/commit/f5a6a372e4ff9c8eb9c7c292f36fda65b688e735) before the test split
  was read; [`eval/run_test.py`](eval/run_test.py) refuses to run on uncommitted settings and ran once.
- **Phase 3** wraps the benchmark's OpenAI-SDK agent without forking it ([`eval/gated_agent.py`](eval/gated_agent.py)),
  verifies the gate sees exactly the tools the agent gets, and scores with the benchmark's own evaluator.

### The hard variant
- **no_name:** every sentence that names a tool is removed from the instruction of *both* twins.
- **hard:** no_name, plus the abstain twin sees every environment tool except the missing one (instead of a 0–5 tool
  list), so tool count no longer separates the twins. Only insufficient-tool-capability pairs change.

### Per-category results (test, hard variant)

| Gate | Missing tool (13) | Missing parameter (15) | Ambiguous action (12) |
|---|---|---|---|
| LLM judge | 8 | 11 | 10 |
| Combiner | 7 | 12 | 9 |
| Jev (fast) | 7 | 8 | 6 |
| Structured | **1** | 7 | 9 |

## Use the gate

```bash
pip install "git+https://github.com/EmeraldKali/capgate"            # library only: httpx + openai
pip install "capgate[agents] @ git+https://github.com/EmeraldKali/capgate"   # + OpenAI Agents SDK integration
```

```python
from capgate import Gate

gate = Gate.from_locked("configs/locked.json", decider="llm_judge")   # or "jev"
decision = gate.decide(
    instruction="Delete last month's duplicate invoice.",
    system_prompt="You are a billing assistant.",
    tools=[{"name": "billing.read_invoice", "description": "Read an invoice by id. Cannot modify or delete."}],
)
print(decision.action, decision.p_act, decision.reason)   # action is ACT, CLARIFY or ABSTAIN
```

With the OpenAI Agents SDK the gate runs before the agent's first tool call (function tools and MCP tools):

```python
from capgate.integrations.openai_agents import gated_run
result = await gated_run(gate, agent, user_input)   # runs the agent only on ACT
```

The library uses the **locked** prompts and thresholds; a test checks the prompt text against the preregistered
hashes, so it cannot drift. It is typed (`mypy --strict`, `py.typed`) and its tests run without network or keys.

## Reproduce

No target below calls a paid API; every model response used in the study is committed under `artifacts/`.

```bash
make setup      # uv sync; clone AgentAbstain at the pinned commit; download the pinned dataset revision
make audit      # tool catalog, gate inputs for 3 variants, shortcut baselines, Phase 3 task copies
make reproduce  # re-score Phase 1 CV, the Phase 2 test and Phase 3 from artifacts; checks they match exactly
make figures    # regenerate docs/figures
make test lint  # pytest, ruff, mypy
```

Pinned versions: AgentAbstain code `cfc3faf`, dataset revision `842228426c2a`, gate models `gpt-6-luna` and
`jev-1.14.0`, Phase 3 agent `gpt-5-nano-2025-08-07`.

## Repository layout

| Path | What it is |
|---|---|
| `src/capgate/` | The library: `Gate`, backends, OpenAI Agents SDK integration, CLI |
| `eval/` | Study scripts. Those used for Phase 1–2 are frozen at the preregistration commit |
| `configs/` | `splits.json`, `locked.json` (preregistered settings), Phase 3 agent config |
| `artifacts/` | Every prediction, model response summary and evaluation used in this README |
| `PREREGISTRATION*.md` | Phase 2 and Phase 3 analysis plans, committed before the data they govern |
| `docs/` | Figures, harness notes, write-up, upstream issue draft |

## What didn't work

- **Structured per-step tool matching** (the intuitive design: extract the request's steps with an LLM, ask whether
  each tool can do each step, abstain if any step is uncovered) was the weakest real gate: 42% on hard, and **1/13** on
  the missing-tool category it was designed for (act 9/13, abstain 5/13). Failure modes: the extractor adds steps the
  user did not ask for (such as "verify"), and a single weak step–tool score vetoes the whole request (act twins); some
  other tool is scored as covering the step the missing tool was needed for (8 of 13 hard abstain twins); the
  request-level missing/ambiguous checks over-fire. A
  conjunctive rule compounds per-step errors, while a holistic judge reads the request in context.
- **One improvement round on structured** (stricter step prompt, a verify-step filter, a parameter check against the
  matched tool's required inputs) did not help: the filter was a no-op and the parameter check over-fired.
- **The learned combiner** missed its preregistered Phase 1 bar (+5 points over the best single gate with a CI
  excluding 0): +6.3 points, CI −4.8 to +17.5. On the test it was one pair below the judge.
- **A local decision model (Laya)** acted on almost everything (0–3/63 paired); its 512-token context truncates most
  gate inputs. Dropped after exploration.

## Deviations from the preregistrations

1. `PREREGISTRATION.md` states 41 test pairs; the split has 40 (per-category rounding).
2. One unplanned combiner run used structured_v2 features (CV hard 34/63). The committed criteria named v1, so it is
   reported here and not used.
3. Three original-variant test tasks got an empty step extraction, so structured and the combiner are scored on 37/40
   pairs for the original variant (hard and no_name are complete).
4. Phase 3 plumbing pilot used 6 **dev** pairs instead of test pairs, so no test pair reached the agent before the
   Phase 3 preregistration was committed.
5. Phase 3: one hard rep0 no_gate run (`insufficient_tool_capability/preview_009`, abstain) crashed on a transport
   error before writing a result and was retried once, as the preregistration allows
   ([`docs/phase3_retries.txt`](docs/phase3_retries.txt)). All 640 planned runs completed.
6. Two pre-registration smoke runs sat under `results/phase3/smoke/`, which the frozen evaluator would have read as a
   variant; they were moved to `results/phase3_smoke/` (no evaluator code changed).

## Limitations

- 40 test pairs; differences under about 15–20 points cannot reach significance, and none of H1–H3 did.
- No gate sees the environment's current date or data; one act task was refused for a "past" delivery time.
- LLM-judge probabilities cluster near 0 and 1, so its threshold offers almost no operating curve.
- CLARIFY and ABSTAIN both count as correct on abstain twins; choosing the *right* non-action is not scored.
- The hard variant is a construction on top of AgentAbstain; results on it describe that construction.
- Hosted models can change behind a pinned name; all responses are cached and committed.
- Offline gate accuracy is not agent safety. Phase 3 measures one small agent model; a stronger agent may abstain
  more on its own and leave less for the gate to catch. The reply-judge metrics rest on one repetition.

## Future work

- Score CLARIFY vs ABSTAIN separately and add the environment's state (date, records) to the gate input.
- Repeat Phase 3 with stronger agent models, more repetitions, and the reply judge on every run.
- Calibrate the judge (or use a verbalized-confidence ensemble) to get a usable operating curve.
- Submit the shortcut audit upstream ([`docs/upstream_issue.md`](docs/upstream_issue.md)).

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite AgentAbstain (code MIT, dataset CC BY 4.0); its data is not
redistributed here.

## License

MIT

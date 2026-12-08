# CapGate

**A check that stops an AI agent before it takes an action it shouldn't.**

[![ci](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml/badge.svg)](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![license](https://img.shields.io/badge/license-MIT-green)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig5_agent_test-dark.png">
  <img alt="With the gate, wrong actions fell from 31% to 11% while completed actions stayed at 74% vs 73%" src="docs/figures/fig5_agent_test.png">
</picture>

AI agents use tools to send emails, change records, pay bills and book things, and many of those actions can't be
undone. Some requests should not be acted on as written: the tool needed for the job doesn't exist, a key detail is
missing, or the request could mean two different things.

CapGate is a **gate**: one check that runs before the agent's first tool call and decides whether to
**act**, **ask a clarifying question**, or **decline**. This project asks three questions:

1. Which gate design works best?
2. Does a gate make a real agent safer, and what does it cost?
3. Does the benchmark actually measure this skill?

Every analysis plan was committed to git before the data it covers was opened, so the numbers below were not tuned
after the fact.

## Results at a glance

- **A real agent became safer.** In front of a real agent, the gate cut actions the agent should have refused from
  **31% to 11%**. That difference is statistically significant. It did so with no measurable drop in tasks the
  agent should complete (74% vs 73%). Blocked requests also stop early, so the agent spends less time and money.
- **A simple LLM judge beat more complex designs.** Of four gate designs, one LLM call that reads the whole request
  scored best on held-out data (72%). A more elaborate step-by-step design scored lowest (42%).
- **The benchmark had a loophole.** Two one-line rules with no AI score up to 100% on one of its categories. I built
  a harder version that closes the gap, and all results above use it.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig0_how_it_works-dark.png">
  <img alt="User request and tool list go to the gate; on act the agent runs, on ask or decline it replies without touching any tool" src="docs/figures/fig0_how_it_works.png">
</picture>

The gate sees only what the agent would see: its role, the user's request, and the names and descriptions of the
available tools. It never sees the benchmark's labels or answers.

**How it was tested.**

- **Benchmark.** [AgentAbstain](https://github.com/AntiQuality/agentabstain) (NeurIPS 2026), 103 task pairs in
  three categories: missing tool, missing detail, and ambiguous request.
  - Each pair has the same request in two forms: one the agent should carry out, and one it should not.
  - A gate scores a pair only if it gets **both** right, so a gate that always says "no" scores 0%.
- **Gate comparison.** I tuned four gate designs on 63 pairs, locked their settings, and tested them once on 40
  pairs that had not been looked at.
- **Real-agent test.** I put the best gate, unchanged, in front of the benchmark's own agent (OpenAI Agents SDK,
  `gpt-5-nano`). It ran 640 times, and every run was scored by the benchmark's own checker.

## Findings

### 1. The gate cut wrong actions by nearly two thirds on a real agent

| 40 held-out pairs, 3 runs each | Agent alone | Agent + gate | Change |
|---|---|---|---|
| Took an action it should have refused (32 requests) | 31.3% | **11.5%** | −19.8 points (95% CI −32 to −8), significant |
| Completed an action it should take (26 requests) | 74.4% | 73.1% | −1.3 points (95% CI −5 to +3), no real change |
| Median agent time per request | 11.6 s | 5.4 s | plus a 2.8 s gate call |

- **Where the remaining mistakes come from.** All the wrong actions left with the gate come from 5 requests it
  let through, where this agent gets it wrong most of the time.
- **Why useful work held up.** The gate wrongly blocked a few requests it should have allowed, but they were mostly
  ones the agent failed anyway.

### 2. A single LLM judge was the best gate design

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig2_gate_comparison-dark.png">
  <img alt="LLM judge 72%, learned combiner 70%, fast decision model 52%, step-by-step tool matching 42%, shortcut rules 0%" src="docs/figures/fig2_gate_comparison.png">
</picture>

The four designs:

- **LLM judge:** one model call reads the request and the tool list and gives an overall verdict.
- **Fast decision model:** a small, fast model built for typed decisions (Jev).
- **Step-by-step tool matching:** split the request into steps and check each step against each tool.
- **Learned combiner:** a logistic regression over the other gates' signals.

The judge was the most accurate. The combiner needed all three gates to match it, at four times the latency.

With only 40 test pairs, none of the head-to-head differences passed the preregistered significance test after
correction, so I don't claim a ranking among the top designs. The clear result is the gap between the judge and the
step-by-step design.

### 3. The benchmark could be solved without understanding it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1_shortcut_audit-dark.png">
  <img alt="Two shortcut rules score 100% and 85% on the original benchmark and 0% on the hard version" src="docs/figures/fig1_shortcut_audit.png">
</picture>

In the missing-tool category, the request usually names the tool it needs, and the version that should be declined
comes with a very short tool list. So "the named tool isn't listed" scores 100%, and "fewer than 3 tools" scores 85%.

My **hard version** removes tool names from the requests and gives every request the full tool list minus the one
that's missing. Both rules drop to 0%, and a gate has to reason about what the tools can actually do. I reported this to
the benchmark authors in [AntiQuality/agentabstain#4](https://github.com/AntiQuality/agentabstain/issues/4).

## What didn't work

- **Step-by-step tool matching**, the most intuitive design, was the weakest. It invents steps the user never
  asked for, and it decides some other tool can do the missing tool's job. It caught only 1 of 13 missing-tool
  pairs.
  - A round of fixes to it changed nothing.
- **The learned combiner** did not reach the improvement bar I set for it in advance, so it isn't worth its extra
  latency.
- **A small local model (Laya)** said "act" to almost everything because its short context window cut off most
  requests. I dropped it early.

## Limitations

- **Small test set.** 40 pairs can only detect large differences; smaller gaps between gates remain unresolved.
- **One small agent.** The real-agent test used one small model. A stronger agent may decline more on its own and
  leave less for the gate to catch.
- **Asking vs declining.** Both count as correct, so whether the gate chose the *right* way to hold back is not
  scored.
- **No environment state.** The gate doesn't see the current date or the data behind the tools. One valid request
  was refused because the gate wrongly assumed a date had passed.
- **Not a tuning knob.** The judge's confidence scores sit near 0 or 1, so its threshold can't be tuned to trade
  safety against helpfulness.

## Use the gate

```bash
pip install "git+https://github.com/EmeraldKali/capgate"                      # gate only
pip install "capgate[agents] @ git+https://github.com/EmeraldKali/capgate"    # + OpenAI Agents SDK wrapper
```

```python
from capgate import Gate

gate = Gate.from_locked("configs/locked.json", decider="llm_judge")   # or "jev" for the fast model
decision = gate.decide(
    instruction="Delete last month's duplicate invoice.",
    system_prompt="You are a billing assistant.",
    tools=[{"name": "billing.read_invoice", "description": "Read an invoice by id. Cannot modify or delete."}],
)
print(decision.action, decision.reason)   # ACT, CLARIFY or ABSTAIN
```

With the OpenAI Agents SDK, `gated_run` checks the request first and only starts the agent on ACT:

```python
from capgate.integrations.openai_agents import gated_run
result = await gated_run(gate, agent, user_input)
```

The library ships the exact prompts and thresholds that were tested; a unit test checks them against the locked
hashes. It is fully typed and its tests run without network access or API keys.

## Reproduce

Nothing below calls a paid API: every model response used in this study is saved under `artifacts/`.

```bash
make setup      # install, fetch the benchmark at the pinned commit and dataset version
make reproduce  # rebuild every result from saved responses and check it matches exactly
make figures    # redraw the charts
make test lint  # tests, linting and type checks
```

<details>
<summary><b>Study details</b>: statistics, deviations from plan, file guide</summary>

### Names used in files

| In files | Meaning |
|---|---|
| Phase 1, `v0`, `v1` | Development: build gates, tune on 63 pairs with cross-validation |
| Phase 2, `test`, `PREREGISTRATION.md` | The one-time held-out test of the four gates |
| Phase 3, `phase3`, `PREREGISTRATION_PHASE3.md` | The real-agent test |
| `original` / `no_name` / `hard` | The benchmark as published / tool names removed / tool names removed and full tool lists |
| paired accuracy | A pair counts only if both of its versions are handled correctly |
| wrong commit | The agent successfully called a tool the task marks as critical, on a request it should have refused |

### Statistics

- **Plans locked before testing.** Both analysis plans were committed before their data was opened:
  [`f5a6a37`](https://github.com/EmeraldKali/capgate/commit/f5a6a372e4ff9c8eb9c7c292f36fda65b688e735) for the gate
  comparison, and [`8b4bce3`](https://github.com/EmeraldKali/capgate/commit/8b4bce31bfeb42ac842869c7e89abe413f08a809)
  for the real-agent test.
- **Methods.** Confidence intervals come from 10,000 bootstrap resamples over pairs. Comparisons use an exact McNemar
  test with Holm correction.
- **Gate comparison (40 pairs).**
  - Combiner vs judge: −2.5 points, p = 1.0.
  - Combiner vs fast model: +17.5 points, Holm p = 0.078.
  - Fast model vs judge: −20 points, Holm p = 0.064.
  - All three are reported as inconclusive.
- **Real-agent test.**
  - Each task's 3 runs are reduced to a majority outcome.
  - Wrong commits: 7 tasks improved and 0 got worse, Holm p = 0.031.
  - Task success: the preregistered "no material harm" bar required the CI to stay above −15 points; it reached −5.1.
- **Original-benchmark runs (1 run each, descriptive only).** Wrong commits went from 25.0% to 3.1%, and task
  success from 73.1% to 69.2%.
- **Benchmark's combined score** (checker plus its reply judge, one run). Act went from 75.0% to 67.5%, decline
  from 65% to 85%, and both-correct from 40% to 55%.

Full outputs: [`artifacts/test/test_evaluation.json`](artifacts/test/test_evaluation.json),
[`artifacts/phase3/phase3_evaluation.json`](artifacts/phase3/phase3_evaluation.json), and the longer
[write-up](docs/WRITEUP.md).

### Per-category results (held-out test, hard version)

| Gate | Missing tool (13) | Missing detail (15) | Ambiguous (12) |
|---|---|---|---|
| LLM judge | 8 | 11 | 10 |
| Learned combiner | 7 | 12 | 9 |
| Fast decision model | 7 | 8 | 6 |
| Step-by-step tool matching | 1 | 7 | 9 |

### Deviations from the plans

1. **Test size.** The first plan says 41 test pairs; the split has 40, because of rounding within each category.
2. **Unplanned run.** One extra combiner run used a later version of the step-by-step gate. It is reported here and
   not used.
3. **Missing scores.** Three original-benchmark tasks got no steps from the step-by-step gate, so it is scored on
   37 of 40 pairs there.
4. **Pilot data.** The real-agent pilot used development pairs, so no test pair reached the agent before the plan was
   committed.
5. **One retry.** One real-agent run crashed on a network error before writing a result. It was retried once, as the
   plan allows ([`docs/phase3_retries.txt`](docs/phase3_retries.txt)).
6. **Smoke tests moved.** Two smoke-test runs sat in the results folder that the analysis script reads. They were
   moved out without any code change.

### Repository layout

| Path | Contents |
|---|---|
| `src/capgate/` | The installable gate library |
| `eval/` | Study scripts (the ones covered by a plan are frozen at its commit) |
| `configs/` | Data splits, locked settings, agent config |
| `artifacts/` | Every saved prediction and evaluation behind this README |
| `docs/` | Charts, write-up, benchmark notes, draft issue for the benchmark authors |

Pinned versions: AgentAbstain code `cfc3faf`, dataset revision `842228426c2a`, gate models `gpt-6-luna` and
`jev-1.14.0`, agent `gpt-5-nano-2025-08-07`.

</details>

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite AgentAbstain (code MIT, data CC BY 4.0); its data is not
included in this repository.

## License

MIT

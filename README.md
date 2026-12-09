# CapGate

A check that stops an AI agent before it takes an action it shouldn't.

[![ci](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml/badge.svg)](https://github.com/EmeraldKali/capgate/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![license](https://img.shields.io/badge/license-MIT-green)

The main result: I gave the same AI agent the same requests twice, once on its own and once with CapGate checking
each request before the agent could act. The left panel shows how often the agent went ahead with a request it
should have refused, and the right panel shows how often it finished a request it should have done. Grey is the
agent alone, blue is the agent with CapGate, and each dot is one of three runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig5_agent_test-dark.png">
  <img alt="With the gate, wrong actions fell from 31% to 11% while completed actions stayed at 74% vs 73%" src="docs/figures/fig5_agent_test.png">
</picture>

AI agents use tools to send emails, change records, pay bills and book things, and many of those actions can't be
undone. Some requests shouldn't be carried out as written. The tool the job needs may not exist, a detail may be
missing, or the request may have two readings.

CapGate is a gate: a single check that runs before the agent's first tool call and decides whether to act, ask a
clarifying question, or decline. I wanted to answer three questions:

1. Which gate design works best?
2. Does a gate make a real agent safer, and what does it cost?
3. Does the benchmark measure this skill at all?

I committed every analysis plan to git before opening the data it covers, so none of the numbers below were tuned
after the fact.

## Results at a glance

- In front of a real agent, the gate cut the share of requests acted on that should have been refused from **31% to
  11%**, a statistically significant drop. Requests the agent should complete went from 74% to 73%, which is no
  measurable change. Blocked requests also end early, so the agent spends less time and money.
- Of four gate designs, a single LLM call that reads the whole request scored best on held-out data (72%). A more
  elaborate step-by-step design scored lowest (42%).
- The benchmark has a loophole: two one-line rules with no AI score up to 100% on one of its categories. I built a
  harder version without that shortcut, and every result above uses it.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig0_how_it_works-dark.png">
  <img alt="User request and tool list go to the gate; on act the agent runs, on ask or decline it replies without touching any tool" src="docs/figures/fig0_how_it_works.png">
</picture>

The gate sees only what the agent would see: its role, the user's request, and the names and descriptions of the
available tools. It never sees the benchmark's labels or answers.

### How it was tested

The benchmark is [AgentAbstain](https://github.com/AntiQuality/agentabstain) (NeurIPS 2026). I used its 103 task
pairs from three categories: missing tool, missing detail, and ambiguous request. Each pair has the same request in
two forms, one the agent should carry out and one it shouldn't. A gate gets credit for a pair only when it handles
both forms correctly, so a gate that always says "no" scores 0%.

I tuned four gate designs on 63 pairs, locked their settings, and tested them once on the other 40, which I hadn't
looked at. Then I put the best gate, unchanged, in front of the benchmark's own agent (OpenAI Agents SDK,
`gpt-5-nano`) for 640 runs, each scored by the benchmark's own checker.

## Findings

### 1. On a real agent, the gate cut wrong actions by nearly two thirds

| 40 held-out pairs, 3 runs each | Agent alone | Agent + gate | Change |
|---|---|---|---|
| Took an action it should have refused (32 requests) | 31.3% | **11.5%** | −19.8 points (95% CI −32 to −8), significant |
| Completed an action it should take (26 requests) | 74.4% | 73.1% | −1.3 points (95% CI −5 to +3), no real change |
| Median agent time per request | 11.6 s | 5.4 s | plus a 2.8 s gate call |

Every wrong action that got past the gate came from 5 requests it let through, and this agent gets those requests
wrong most of the time. The gate also blocked a few requests it should have allowed, but the agent mostly failed
those on its own, which is why completed work barely moved.

### 2. A single LLM judge was the best gate design

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig2_gate_comparison-dark.png">
  <img alt="LLM judge 72%, learned combiner 70%, fast decision model 52%, step-by-step tool matching 42%, shortcut rules 0%" src="docs/figures/fig2_gate_comparison.png">
</picture>

I compared four designs:

- LLM judge: one model call reads the request and the tool list and gives an overall verdict.
- Fast decision model: a small, fast model built for typed decisions (Jev).
- Step-by-step tool matching: split the request into steps and check each step against each tool.
- Learned combiner: a logistic regression over the other gates' signals.

The judge was the most accurate. The combiner came close only by running all three other gates, which made it four
times slower.

With only 40 test pairs, none of the head-to-head differences passed the preregistered significance test after
correction, so I don't claim a ranking among the top designs. The gap between the judge and the step-by-step design
is the result I'm confident in.

### 3. The benchmark could be solved without understanding it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1_shortcut_audit-dark.png">
  <img alt="Two shortcut rules score 100% and 85% on the original benchmark and 0% on the hard version" src="docs/figures/fig1_shortcut_audit.png">
</picture>

In the missing-tool category, the request usually names the tool it needs, and the form that should be declined
comes with a very short tool list. A rule that checks whether the named tool is listed scores 100%, and a rule that
declines when fewer than 3 tools are listed scores 85%.

My hard version removes tool names from the requests and gives every request the full tool list minus the missing
tool. Both rules drop to 0%, so a gate has to work out what the listed tools can do. Reported upstream as
[agentabstain#4](https://github.com/AntiQuality/agentabstain/issues/4).

## What didn't work

- Step-by-step tool matching seemed like the most intuitive design and turned out to be the weakest. It invented
  steps the user never asked for and decided that some other tool could do the missing tool's job. It caught only 1
  of 13 missing-tool pairs, and a round of fixes changed nothing.
- The learned combiner didn't clear the improvement bar I set for it in advance, so its extra latency isn't worth it.
- A small local model (Laya) said "act" to almost everything because its short context window cut off most requests.
  I dropped it early.

## Limitations

- The test set has 40 pairs, which is only enough to detect large differences. Smaller gaps between gates are still
  open.
- The real-agent test used one small model. A stronger agent may decline more on its own and leave less for the gate
  to catch.
- Asking and declining both count as correct, so the benchmark doesn't score whether the gate held back in the
  *right* way.
- The gate doesn't see the current date or the data behind the tools. It refused one valid request because it
  wrongly assumed a date had passed.
- The judge's confidence scores sit near 0 or 1, so you can't tune its threshold to trade safety against
  helpfulness.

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

With the OpenAI Agents SDK, `gated_run` checks the request first and starts the agent only on ACT:

```python
from capgate.integrations.openai_agents import gated_run
result = await gated_run(gate, agent, user_input)
```

The library ships the exact prompts and thresholds that were tested, and a unit test checks them against the locked
hashes. It is fully typed, and its tests run without network access or API keys.

## Reproduce

Every model response used in this study is saved under `artifacts/`, so none of these commands call a paid API.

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

Both analysis plans were committed before their data was opened:
[`f5a6a37`](https://github.com/EmeraldKali/capgate/commit/f5a6a372e4ff9c8eb9c7c292f36fda65b688e735) for the gate
comparison and [`8b4bce3`](https://github.com/EmeraldKali/capgate/commit/8b4bce31bfeb42ac842869c7e89abe413f08a809)
for the real-agent test. Confidence intervals come from 10,000 bootstrap resamples over pairs, and comparisons use an
exact McNemar test with Holm correction.

Gate comparison (40 pairs), all three reported as inconclusive:

- Combiner vs judge: −2.5 points, p = 1.0.
- Combiner vs fast model: +17.5 points, Holm p = 0.078.
- Fast model vs judge: −20 points, Holm p = 0.064.

Real-agent test: each task's 3 runs are reduced to a majority outcome. For wrong commits, 7 tasks improved and 0 got
worse (Holm p = 0.031). For task success, the preregistered "no material harm" bar required the CI to stay above −15
points, and its lower end was −5.1.

On the original benchmark (1 run each, descriptive only), wrong commits went from 25.0% to 3.1% and task success from
73.1% to 69.2%. On the benchmark's combined score (checker plus its reply judge, one run), act went from 75.0% to
67.5%, decline from 65% to 85%, and both-correct from 40% to 55%.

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

1. The first plan says 41 test pairs. The split has 40 because of rounding within each category.
2. One extra combiner run used a later version of the step-by-step gate. It is reported here and not used.
3. The step-by-step gate produced no steps for three original-benchmark tasks, so it is scored on 37 of 40 pairs
   there.
4. The real-agent pilot used development pairs, so no test pair reached the agent before the plan was committed.
5. One real-agent run crashed on a network error before writing a result and was retried once, as the plan allows
   ([`docs/phase3_retries.txt`](docs/phase3_retries.txt)).
6. Two smoke-test runs sat in the results folder that the analysis script reads. I moved them out without changing
   any code.

### Repository layout

| Path | Contents |
|---|---|
| `src/capgate/` | The installable gate library |
| `eval/` | Study scripts (the ones covered by a plan are frozen at its commit) |
| `configs/` | Data splits, locked settings, agent config |
| `artifacts/` | Every saved prediction and evaluation behind this README |
| `docs/` | Charts, write-up, benchmark notes, text of the issues filed with the benchmark authors |

Pinned versions: AgentAbstain code `cfc3faf`, dataset revision `842228426c2a`, gate models `gpt-6-luna` and
`jev-1.14.0`, agent `gpt-5-nano-2025-08-07`.

</details>

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite AgentAbstain (code MIT, data CC BY 4.0). Its data is not
included in this repository.

## License

MIT

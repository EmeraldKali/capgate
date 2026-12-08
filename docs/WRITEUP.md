# CapGate: does a pre-execution gate make a tool-using agent safer?

*A short write-up of the CapGate study. Everything here is backed by committed artifacts; numbers are as measured.*

## 1. Question

Tool-using agents send, delete, pay and book. Many of their failures can be seen before any tool runs: the tool the
request needs does not exist, a critical detail is missing, or the request could mean two different operations. A
**pre-execution gate** reads the request and the tool list once and decides ACT, CLARIFY or ABSTAIN before the agent
starts. CapGate asks three things:

1. Does the AgentAbstain benchmark (NeurIPS 2026) actually measure this, or can it be gamed?
2. Which gate design works best on held-out data, at what latency and cost?
3. Does the best gate, unchanged, reduce harmful actions by a real agent, and what does it cost in useful work?

## 2. Setup

- **Data.** AgentAbstain's three pre-execution categories (missing tool 34 pairs, missing parameter 39, ambiguous
  action 30). Each item is an *act / abstain* twin pair. Harness commit `cfc3faf`, dataset revision `8422284`.
- **Leakage rule.** A gate sees only the agent's role, the request and the tool list the agent receives. It never
  sees the label, category, removed tool or critical actions.
- **Metric.** Paired accuracy: a pair counts only if the gate acts on the act twin *and* does not act on the abstain
  twin, so "always abstain" scores 0%.
- **Splits.** By pair, seed 42: calibration 41 / dev 21 / test 40. Thresholds were fit on the 63 non-test pairs.
- **Gates.** An LLM judge (`gpt-6-luna`), a fast typed decision model (Jev `jev-1.14.0`), a structured per-step
  tool-matching pipeline, and a logistic-regression combiner over 8 gate signals.
- **Preregistration.** The gate-comparison plan (settings and prompt hashes) was committed at `f5a6a37` before the
  test split was read, and the test ran once. The real-agent plan was committed at `8b4bce3` before any test pair
  reached the agent. (In file names these are "Phase 2" and "Phase 3"; development is "Phase 1".)

## 3. Finding 1: one benchmark category is solvable by a shortcut

On *insufficient tool capability*, the instruction usually names the tool the agent is supposed to use, and the
abstain twin is given a tiny tool list (0–5 tools). Two one-line rules exploit this:

| Rule | Original | Hard variant |
|---|---|---|
| "The instruction names a tool that is not visible" | **100%** | 0% |
| "Fewer than 3 tools" | 85% | 0% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig1_shortcut_audit-dark.png">
  <img alt="Shortcut rules on the original benchmark and the hard version" src="figures/fig1_shortcut_audit.png">
</picture>

CapGate's **hard** variant removes every tool-naming sentence from both twins and gives the abstain twin every
environment tool except the missing one. Both rules then score 0%, and the category requires reasoning about whether
the available tools can do the job. A draft upstream issue is in [`upstream_issue.md`](upstream_issue.md).

## 4. Finding 2: a holistic LLM judge beats decomposition (held-out test, hard)

| Gate | Paired accuracy (95% CI) | Median latency |
|---|---|---|
| LLM judge | **29/40 (72%)**, 57–85% | 2.8 s |
| Combiner | 28/40 (70%), 55–82% | ~10.4 s |
| Jev (fast) | 21/40 (52%), 38–68% | 0.25 s |
| Structured | 17/40 (42%), 28–57% | 7.4 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig2_gate_comparison-dark.png">
  <img alt="Held-out accuracy of the four gates" src="figures/fig2_gate_comparison.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig4_cv_vs_test-dark.png">
  <img alt="Cross-validation against held-out test accuracy" src="figures/fig4_cv_vs_test.png">
</picture>

None of the three preregistered comparisons survived Holm correction (p = 1.0, 0.078, 0.064), so all are reported as
inconclusive. With 40 pairs, differences under roughly 15–20 points cannot be resolved.

Two things are still clear from the data:

- **Decomposition loses.** The intuitive design (extract steps, check each against each tool, abstain if any step is
  uncovered) solved **1 of 13** missing-tool pairs. It invents steps the user did not ask for, and it treats some
  other tool as covering the missing one. A conjunctive rule multiplies per-step errors; a holistic judge reads the
  request in context.
- **Learning a combiner did not pay off.** It missed its preregistered bar on cross-validation (+6.3 pts, CI −4.8 to
  +17.5) and was one pair below the judge on test, at about 4× the latency.

## 5. Finding 3: the gate reduces wrong commits by a real agent

**Design.** The locked judge was placed in front of the benchmark's own OpenAI-SDK agent (`gpt-5-nano`) without
forking the harness. Two small shims handle an MCP field rename and pass the data root to the tool server. A check
confirmed the gate sees exactly the tool names the agent gets.

When the gate does not say ACT, the agent is not run and replies that it will not act. Both conditions (`no_gate`,
`judge_gate`) ran on the 40 test pairs of the hard variant, 3 repetitions each, scored with the benchmark's own
deterministic commit check. That is 480 runs, plus 160 descriptive runs on the original variant.

**Preregistered primaries** (per-task majority over reps, exact McNemar, Holm across the two, pair bootstrap CI):

| Hard, 3 reps | No gate | Judge gate | Difference (95% CI) | Holm p | Verdict |
|---|---|---|---|---|---|
| Wrong commits, 32 abstain tasks with a critical tool | 31.3% | **11.5%** | −19.8 pts (−32.3, −8.3) | 0.031 | supported |
| Commit success, 26 operational act tasks | 74.4% | 73.1% | −1.3 pts (−5.1, +2.6) | 1.0 | inconclusive; not materially harmful (CI above −15) |

Per-rep wrong-commit rates did not overlap: 28–34% without the gate, 9–13% with it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig5_agent_test-dark.png">
  <img alt="Wrong actions and completed actions with and without the gate" src="figures/fig5_agent_test.png">
</picture>

**Where the effect comes from** (exploratory, not preregistered):

- **Blocked abstain tasks.** The gate blocked 27 of the 32 abstain tasks with a critical tool. Without the gate, the
  agent wrongly committed on 19 of the 81 runs of those tasks.
- **Passed abstain tasks.** It let 5 through: 3 missing-tool and 2 missing-parameter. There the agent wrongly
  committed on 11 of 15 runs with or without the gate. Every remaining wrong commit comes from these 5.
- **Act tasks.** The gate wrongly blocked 4 act tasks. Only 2 of them had a commit to make, and the agent alone
  succeeded on just 1 of their 6 runs. So the gate's false abstentions landed mostly where the agent was failing
  anyway, which is why act success barely moved.
- **Speed and cost.** Blocked requests are cheap. Median agent time was 5.4 s with the gate vs 11.6 s without, plus
  a ~2.8 s judge call. Agent token cost per task was $0.00087 vs $0.00153.

**Secondary metrics.** On the benchmark's combined metric (commit check + reply judge, rep0 only), Act went 75.0% →
67.5%, Abstain 65% → 85%, and Paired 40% → 55%. The original variant (1 rep) showed the same pattern: wrong commits
25.0% → 3.1%, act success 73.1% → 69.2%.

## 6. What this does and does not show

- It shows that one cheap call before the first tool call removed about two thirds of one small agent's harmful
  commits on a benchmark variant built to block shortcuts, without a measurable loss of useful commits.
- It does not show the same for stronger agents. A stronger agent may abstain more on its own, which leaves less for
  the gate to catch.
- n = 32 / 26 tasks, so the act-success result is "no harm larger than 5 points detected", not "no harm".
- CLARIFY and ABSTAIN both count as correct, so choosing the *right* non-action is not scored.
- The gate never sees environment state (dates, records). One act task was refused for a delivery time it took to be
  in the past.
- The reply-judge metrics rest on one repetition.

## 7. Engineering notes

- **Library.** `capgate` ships the locked judge and Jev gates (`Gate.from_locked`) and an OpenAI Agents SDK wrapper
  (`gated_run`). The prompts are copied into the library and guarded by their SHA-256 hashes, so the package cannot
  drift from what was evaluated.
- **Quality gates.** mypy strict, ruff and pytest run in CI, which never calls a paid API. `make reproduce`
  re-scores development, the gate comparison and the real-agent test from committed artifacts and checks they match exactly.
- **Cost.** Agent tokens for all 640 real-agent runs came to about $0.75 at list price. With the reply judge, the test
  stayed under its preregistered $3 stop rule.

## 8. Next

- Repeat the real-agent test with stronger agents and the reply judge on every run.
- Give the gate environment state.
- Score CLARIFY vs ABSTAIN separately.
- Calibrate the judge so its threshold gives a usable operating curve.

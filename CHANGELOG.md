# Changelog

## v1.0.0 (2026-12-08)
- Real-agent test ("Phase 3" in file names): locked LLM-judge gate in front of a real OpenAI-SDK agent on AgentAbstain, preregistered at `8b4bce3`
  (`PREREGISTRATION_PHASE3.md`); runner `eval/gated_agent.py`, scoring `eval/commit_check_runs.py`, `eval/evaluate_phase3.py`.
  Result (hard, 3 reps): wrong commits on abstain tasks 31.3% → 11.5% (Holm p = 0.031, supported); act-task commit
  success 74.4% → 73.1% (inconclusive, within the −15 pt harm margin). Artifacts in `artifacts/phase3/`.
- `capgate` library: `Gate.from_locked(...).decide(...)`, LLM-judge and Jev backends, OpenAI Agents SDK integration, CLI;
  typed (`mypy --strict`), unit tests without network.
- Reproducibility: `Makefile` (`setup`, `audit`, `reproduce`, `figures`), pinned AgentAbstain commit and dataset revision,
  `scripts/check_reproduction.py`; figures in `docs/figures/`.
- README, `docs/WRITEUP.md`, `docs/upstream_issue.md`, `CITATION.cff`.

## v2-test (2026-11-23)
- One-time held-out test of the four locked gates (preregistered at `f5a6a37`); results in `artifacts/test/`.

## v1-phase1 (2026-11-23)
- LLM-judge baseline, improvement round on the structured gate (no gain), learned combiner (preregistered criterion not met).

## exploration (2026-11-23)
- Jev vs Laya decision models, naive vs structured gates, shortcut audit and hard variant.

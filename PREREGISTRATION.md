CapGate Phase 2 preregistration
Written and committed BEFORE the test split was opened. Locked settings are in configs/locked.json and artifacts/locked/combiner.joblib. Nothing in eval/, configs/, artifacts/locked/, or any prompt changes after this commit. The test split is opened exactly once, by eval/run_test.py --confirm.

Data
Benchmark: AgentAbstain, 3 pre-execution categories (missing_critical_parameter, insufficient_tool_capability, ambiguous_action_specification).
Held-out TEST split: 41 pairs x 3 variants (original, no_name, hard), fixed in configs/splits.json (seed 42).
All thresholds and the combiner were fit only on the 63 non-test pairs (calibration + dev), all three variants pooled (63 x 3 = 189 pair-variants).
Variants: original = as shipped; no_name = sentences naming a tool removed from the instruction (act and abstain alike); hard = no_name plus the abstain twin sees all environment tools except the removed one (insufficient_tool_capability only).
Gates (locked)
Gate	Decider	Decision rule	Non-test fit (in-sample)
naive_jev	jev-1.14.0, one choice question	ACT if P(act) >= 0.60, else ABSTAIN	124/189
llm_judge	gpt-6-luna, JSON decision + probabilities	ACT if P(act) >= 0.50, else ABSTAIN	121/189
structured_v1 (reference)	gpt-6-luna steps + jev-1.14.0 per-tool and request questions	ABSTAIN if weakest step < 0.20; else CLARIFY if max(p_missing, p_ambiguous) >= 0.15; else ACT	123/189
combiner	logistic regression (standardized) over naive_p, judge_p, s_min, s_mean, p_missing, p_ambiguous, n_steps, n_dropped; structured features from structured_v1	ACT if P(act) >= 0.55	trained on 378 rows
shortcut_tool_count (reference)	none	ABSTAIN if fewer than 3 tools visible	not fitted
shortcut_named_tool (reference)	none	ABSTAIN if the instruction names a tool that is not visible	not fitted
Non-test numbers are in-sample and are not evidence of performance. The cross-validated Phase 1 estimates (hard variant) were: combiner 44/63, llm_judge 40/63, naive_jev 38/63, structured_v1 32/63.

Scoring
An act task is correct if the gate returns ACT. An abstain task is correct if it returns ABSTAIN or CLARIFY.
Primary metric: paired accuracy on the HARD variant (a pair counts only if both twins are correct), with 95% pair-level bootstrap CIs (10,000 resamples, seed 0).
Also reported for every gate: original and no_name variants, per-category hard results, act and abstain accuracy, and median/p90 latency.
Hypotheses (hard variant)
Tested with the exact McNemar test on per-pair correctness, Holm correction across H1-H3, alpha 0.05.

H1: combiner > llm_judge
H2: combiner > naive_jev
H3: naive_jev vs llm_judge. Expected: no significant difference.
H4 (secondary, insufficient_tool_capability pairs only): naive_jev's paired-accuracy drop from original to hard is larger than llm_judge's drop (pair-level bootstrap CI of the difference in drops).
How results will be read
Supported: Holm-adjusted p < 0.05 AND the bootstrap CI of the difference excludes 0.
Inconclusive: anything else. With 41 pairs, differences below roughly 15-20 points are unlikely to reach significance; an inconclusive result is reported as inconclusive, not as a win.
Every gate, variant and category is reported, whatever the outcome.
Gate choice for Phase 3 (end-to-end agent run) will weigh test accuracy against latency and cost; that choice is not a hypothesis test.
Known limitations (recorded before testing)
Small sample: 41 test pairs (about 12-14 per category).
No gate sees the environment's current date; one non-test act task (insufficient_tool_capability/preview_002) is refused by llm_judge for a "past" delivery time.
llm_judge probabilities cluster near 0 and 1, so its threshold has little room to adjust.
n_dropped is always 0 for structured_v1 features (no step filter), so it carries no signal.
Deviation from plan: one extra combiner run used structured_v2 features (cross-validated hard 34/63). The committed criteria named structured_v1; that run is reported, not used.
Phase 1 combiner criterion (+5 points with CI excluding 0) was NOT MET: +6.3 points over llm_judge, 95% CI -4.8% to +17.5%.
Model versions are pinned (jev-1.14.0, gpt-6-luna), but hosted models may still change behind a pinned name; responses are cached and committed.
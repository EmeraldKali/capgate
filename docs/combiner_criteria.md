Combiner success criteria (written before running)
Data: calibration + dev pairs only (test split untouched). 5-fold cross-validation grouped by pair_id (all variants and both twins of a pair stay in one fold). Every method's thresholds are fitted on training folds only.
Structured features come from jev:structured (v1), chosen before running because it had the best calibration paired accuracy (92/126); structured_v2 variants are excluded.

Primary: on the HARD variant, the combiner's cross-validated paired accuracy is at least 5 points above the best single method (naive Jev, LLM judge, structured), AND the 95% pair-level bootstrap CI of the difference excludes 0.

Anything else = no improvement. The combiner is then reported as a negative result and not shipped.
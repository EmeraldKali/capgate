# CapGate reproducibility targets. None of these call a paid API.
HARNESS_REPO := https://github.com/AntiQuality/agentabstain
HARNESS_COMMIT := cfc3faf7ab1cfd4892cde1158d6e43b2f312ddc3
DATASET_REVISION := 842228426c2a703347396501af61c7890972c7ee
HARNESS := third_party/agentabstain

.PHONY: setup audit reproduce figures test lint

## setup: install CapGate, clone AgentAbstain at the pinned commit, download the pinned dataset, build its venv
setup:
	uv sync
	@test -d $(HARNESS)/.git || git clone $(HARNESS_REPO) $(HARNESS)
	git -C $(HARNESS) checkout -q $(HARNESS_COMMIT)
	uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('antiquality/agentabstain', repo_type='dataset', revision='$(DATASET_REVISION)', local_dir='$(HARNESS)/data')"
	cd $(HARNESS) && uv venv -q --python 3.11 .venv && uv pip install -q --python .venv/bin/python -r requirements.txt

## audit: tool catalog, leakage-safe gate inputs (3 variants), splits check, shortcut baselines
audit:
	uv run python eval/build_tool_catalog.py $(HARNESS)/data
	uv run python eval/toolset.py
	uv run python eval/baselines.py
	uv run python eval/build_agent_tasks.py --verify-harness

## reproduce: re-score Phase 1 (CV), Phase 2 (held-out test) and Phase 3 from committed artifacts
reproduce: audit
	uv run python eval/combiner.py --jev artifacts/v0/step5d_predictions_jev.jsonl --judge artifacts/v0/judge_predictions_luna.jsonl
	mkdir -p results && cp artifacts/test/test_predictions_*.jsonl artifacts/test/test_run_info.json results/
	uv run python eval/evaluate_test.py
	uv run python scripts/check_reproduction.py

## figures: regenerate docs/figures from committed artifacts
figures:
	uv run python scripts/make_figures.py

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run mypy

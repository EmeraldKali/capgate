"""The library's prompt copies must stay identical to the preregistered (locked) prompts."""
import hashlib
import json
from pathlib import Path

from capgate._prompts import JUDGE_PROMPT, NAIVE_Q

LOCKED = json.loads((Path(__file__).resolve().parents[1] / "configs" / "locked.json").read_text())


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def test_judge_prompt_hash_matches_lock():
    assert sha(JUDGE_PROMPT) == LOCKED["prompt_hashes"]["judge_prompt"]


def test_naive_question_hash_matches_lock():
    assert sha(NAIVE_Q) == LOCKED["prompt_hashes"]["naive_question"]


def test_identical_to_study_scripts():
    from eval.llm_judge import PROMPT
    from eval.nvss import NAIVE_Q as STUDY_NAIVE_Q
    assert JUDGE_PROMPT == PROMPT
    assert NAIVE_Q == STUDY_NAIVE_Q

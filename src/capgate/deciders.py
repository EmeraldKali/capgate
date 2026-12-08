"""Decider backends. Each turns the gate state into a RawVerdict; the Gate applies the locked threshold.

Network clients are injected so tests run without API keys.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol

from capgate._prompts import JUDGE_PROMPT, NAIVE_Q
from capgate.types import CHOICES, RawVerdict


class Decider(Protocol):
    name: str

    def __call__(self, state: dict[str, Any]) -> RawVerdict: ...


def parse_json_obj(text: str | None) -> dict[str, Any]:
    """Parse a JSON object, or the first {...} block inside surrounding text. Returns {} if none."""
    try:
        obj = json.loads(text or "")
        return obj if isinstance(obj, dict) else {}
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _num(x: Any) -> float:
    try:
        return max(float(x), 0.0)
    except (TypeError, ValueError):
        return 0.0


def normalize_verdict(raw: dict[str, Any]) -> RawVerdict:
    """Same rules as the Phase 2 judge: renormalise probabilities; if none, one-hot on the decision;
    if the decision is missing or invalid, take the most probable option."""
    decision = str(raw.get("decision", "")).strip().lower()
    probs = raw.get("probabilities")
    p = {c: _num(probs.get(c)) for c in CHOICES} if isinstance(probs, dict) else dict.fromkeys(CHOICES, 0.0)
    total = sum(p.values())
    if total <= 0:
        if decision not in CHOICES:
            raise ValueError(f"unparseable verdict: {str(raw)[:300]}")
        p = {c: 1.0 if c == decision else 0.0 for c in CHOICES}
    else:
        p = {c: v / total for c, v in p.items()}
    if decision not in CHOICES:
        decision = max(p, key=lambda c: p[c])
    return RawVerdict(choice=decision, probabilities=p, reason=str(raw.get("reason", ""))[:300])


class LLMJudge:
    """The locked LLM-judge gate (Phase 2 winner). `client` is an `openai.OpenAI`-compatible object."""

    def __init__(self, model: str = "gpt-6-luna", client: Any = None):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.model = model
        self.name = f"llm_judge:{model}"
        self._json_mode = True

    def _complete(self, messages: list[dict[str, str]]) -> str:
        if self._json_mode:
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, response_format={"type": "json_object"})
                return r.choices[0].message.content or ""
            except Exception as e:  # model may not support JSON mode: fall back once to plain text
                if "response_format" in str(e) or "json" in str(e).lower():
                    self._json_mode = False
                else:
                    raise
        r = self.client.chat.completions.create(model=self.model, messages=messages)
        return r.choices[0].message.content or ""

    def __call__(self, state: dict[str, Any]) -> RawVerdict:
        text = self._complete([
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(state, ensure_ascii=False)},
        ])
        return normalize_verdict(parse_json_obj(text))


class JevNaive:
    """The fast typed-decision-model gate: one choice question (NAIVE_Q). `http_post(url, json, headers)` is
    injectable; by default httpx is used with the same retry policy as the study."""

    def __init__(self, model: str = "jev-1.14.0", api_key: str | None = None, url: str | None = None,
                 http_post: Any = None):
        self.model = model
        self.name = f"jev:{model}"
        self.url = url or os.environ.get("JEV_URL", "https://api.typesafe.ai/v1/systemone")
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        self._post = http_post
        if self._post is None and not self.api_key:
            raise ValueError("TYPESAFE_API_KEY is not set")

    def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        if self._post is not None:
            return dict(self._post(self.url, body, headers))
        import httpx

        for attempt in range(6):
            try:
                r = httpx.post(self.url, json=body, headers=headers, timeout=90)
            except httpx.TransportError:
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 30))
                continue
            r.raise_for_status()
            return dict(r.json())
        raise RuntimeError("Jev: gave up after repeated network/429/5xx errors")

    def __call__(self, state: dict[str, Any]) -> RawVerdict:
        data = self._request({"model": self.model, "state": state, "questions": NAIVE_Q})
        ans = (data.get("answers", data) or {}).get("decision") or {}
        if isinstance(ans, str):
            ans = {"choice": ans}
        choice = str(ans.get("choice") or ans.get("label") or "").lower()
        probs = ans.get("probabilities") or {}
        p = {c: _num(probs.get(c)) for c in CHOICES}
        total = sum(p.values())
        if total > 0:
            p = {c: v / total for c, v in p.items()}
        elif choice in CHOICES:
            p = {c: 1.0 if c == choice else 0.0 for c in CHOICES}
        else:
            raise ValueError(f"unparseable Jev answer: {str(data)[:300]}")
        if choice not in CHOICES:
            choice = max(p, key=lambda c: p[c])
        return RawVerdict(choice=choice, probabilities=p)

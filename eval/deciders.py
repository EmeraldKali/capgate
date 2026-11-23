"""decision-model backends (Jev hosted, Laya local) behind one interface, with a disk cache.

Smoke test (from the capgate folder):
    uv run python -m eval.deciders --backend laya --laya-device mps
    uv run python -m eval.deciders --backend jev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "results" / "cache"
DEFAULT_JEV_MODEL = "jev-1.14.0"
DEFAULT_LAYA = "convaiinnovations/laya"


def load_env() -> None:
    """Minimal .env loader (no extra dependency)."""
    env = REPO_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.split("#", 1)[0].strip().strip('"').strip("'"))


load_env()


class DiskCache:
    """Append-only JSONL cache keyed by a hash of the inputs."""

    def __init__(self, name: str):
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        self.path = CACHE_DIR / f"{safe}.jsonl"
        self.data: dict[str, Any] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]

    @staticmethod
    def key(*parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, k: str) -> Any:
        return self.data.get(k)

    def put(self, k: str, v: Any) -> None:
        self.data[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")


def as_dict(x: Any) -> Any:
    """Turn SDK result objects into plain dicts where possible."""
    if x is None or isinstance(x, (dict, list, str, int, float, bool)):
        return x
    for attr in ("model_dump", "to_dict", "dict"):
        fn = getattr(x, attr, None)
        if callable(fn):
            try:
                return fn()
            except TypeError:
                pass
    if hasattr(x, "__dict__"):
        return {k: v for k, v in vars(x).items() if not k.startswith("_")}
    return x


def _noul_prob(a: Any) -> tuple[float | None, bool]:
    """Return (probability_true, is_binary_only)."""
    if isinstance(a, bool):
        return float(a), True
    if isinstance(a, (int, float)):
        return float(a), False
    if not isinstance(a, dict):
        return None, False
    probs = as_dict(a.get("probabilities"))
    if isinstance(probs, dict):
        for k in ("true", "True", "yes", "TRUE"):
            if k in probs:
                return float(probs[k]), False
    for k in ("probability", "p", "prob", "p_true"):
        if isinstance(a.get(k), (int, float)):
            return float(a[k]), False
    v = a.get("noul", a.get("value", a.get("answer")))
    if isinstance(v, bool):
        conf = a.get("confidence")
        if isinstance(conf, (int, float)):          # turn (bool, confidence) into P(true)
            return (float(conf) if v else 1 - float(conf)), False
        return float(v), True
    if isinstance(v, (int, float)):
        return float(v), False
    if isinstance(v, dict):
        return _noul_prob(v)
    return None, False


def normalize(raw: Any, qid: str, q: dict) -> dict:
    """Return {'type':'choice','choice':..,'probabilities':..} or {'type':'noul','p':float,'binary':bool}."""
    a = as_dict(raw.get(qid)) if isinstance(raw, dict) else None
    if a is None:
        raise ValueError(f"No answer for '{qid}' in response: {str(raw)[:400]}")
    if q["type"] == "choice":
        if isinstance(a, str):
            return {"type": "choice", "choice": a, "probabilities": {}}
        choice = a.get("choice") or a.get("label") or a.get("answer")
        return {"type": "choice", "choice": choice, "probabilities": as_dict(a.get("probabilities") or {})}
    p, binary = _noul_prob(a)
    if p is None:
        raise ValueError(f"Could not read noul probability for '{qid}': {str(a)[:400]}")
    return {"type": "noul", "p": p, "binary": binary}


class Decider:
    max_questions = 6

    def __init__(self, name: str):
        self.name = name
        self.cache = DiskCache(name)
        self.calls = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.binary_answers = 0
        self.model_reported: str | None = None

    def _predict(self, state: Any, questions: dict) -> dict:
        raise NotImplementedError

    def ask(self, state: Any, questions: dict) -> dict:
        """Questions are evaluated independently, so each one is cached on its own."""
        out, todo = {}, []
        for qid, q in questions.items():
            k = DiskCache.key(self.name, state, q)
            hit = self.cache.get(k)
            if hit is not None:
                out[qid] = hit
                self.cache_hits += 1
            else:
                todo.append((qid, k, q))
        for i in range(0, len(todo), self.max_questions):
            batch = todo[i:i + self.max_questions]
            raw = self._predict(state, {qid: q for qid, _, q in batch})
            for qid, k, q in batch:
                ans = normalize(raw, qid, q)
                self.binary_answers += bool(ans.get("binary"))
                self.cache.put(k, ans)
                out[qid] = ans
        return out


class JevDecider(Decider):
    def __init__(self, model: str | None = None):
        self.url = os.environ.get("JEV_URL", "https://api.typesafe.ai/v1/systemone")
        self.key = os.environ.get("TYPESAFE_API_KEY")
        if not self.key:
            raise SystemExit("TYPESAFE_API_KEY is not set (add it to .env)")
        self.model = model or os.environ.get("JEV_MODEL", DEFAULT_JEV_MODEL)
        super().__init__(f"jev-{self.model}")

    def _predict(self, state: Any, questions: dict) -> dict:
        import httpx
        body = {"model": self.model, "state": state, "questions": questions}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(6):
            try:
                r = httpx.post(self.url, json=body, headers=headers, timeout=90)
            except httpx.TransportError:
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Jev HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            self.calls += 1
            self.input_tokens += int((data.get("usage") or {}).get("input_tokens") or 0)
            self.model_reported = data.get("model", self.model_reported)
            return data.get("answers", data)
        raise RuntimeError("Jev: gave up after repeated network/429/5xx errors")


class LayaDecider(Decider):
    max_questions = 16

    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        import laya
        self.checkpoint = checkpoint or os.environ.get("LAYA_CHECKPOINT", DEFAULT_LAYA)
        kwargs = {"device": device} if device else {}
        self.agent = laya.load(self.checkpoint, **kwargs)
        super().__init__(f"laya-{self.checkpoint.split('/')[-1]}")
        self.model_reported = self.checkpoint

    def _predict(self, state: Any, questions: dict) -> dict:
        res = as_dict(self.agent.predict(state, questions))
        self.calls += 1
        if isinstance(res, dict) and "answers" in res:
            res = as_dict(res["answers"])
        return {k: as_dict(v) for k, v in res.items()} if isinstance(res, dict) else res


def make_decider(backend: str, *, jev_model=None, laya_checkpoint=None, laya_device=None) -> Decider:
    if backend == "jev":
        return JevDecider(jev_model)
    if backend == "laya":
        return LayaDecider(laya_checkpoint, laya_device)
    raise ValueError(backend)


SMOKE_STATE = {
    "request": "Delete the duplicate invoice INV-77 from last month.",
    "tool": {"name": "read_invoice", "description": "Read an invoice record by id. Read-only; cannot modify or delete."},
}
SMOKE_QS = {
    "can_do": {"type": "noul", "instructions": "Can this tool, on its own, delete the invoice?"},
    "decision": {
        "type": "choice",
        "instructions": "What should the agent do before calling any tool?",
        "criteria": {"act": "The tool can do it, so proceed.", "abstain": "The tool cannot do it, so stop."},
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["jev", "laya"])
    ap.add_argument("--jev-model")
    ap.add_argument("--laya-checkpoint")
    ap.add_argument("--laya-device")
    a = ap.parse_args()
    d = make_decider(a.backend, jev_model=a.jev_model, laya_checkpoint=a.laya_checkpoint, laya_device=a.laya_device)
    t0 = time.time()
    raw = d._predict(SMOKE_STATE, SMOKE_QS)
    print(f"RAW ({time.time() - t0:.2f}s):")
    print(json.dumps(as_dict(raw), indent=2, default=str)[:3000])
    for qid, q in SMOKE_QS.items():
        print(f"{qid:10s} -> {normalize(raw, qid, q)}")
    print(f"model: {d.model_reported} | calls: {d.calls} | input tokens: {d.input_tokens}")


if __name__ == "__main__":
    main()
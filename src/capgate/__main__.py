"""`python -m capgate` / `capgate`: decide one request from a JSON file {instruction, system_prompt, tools}."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from capgate.gate import Gate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="capgate", description=__doc__)
    ap.add_argument("request", help="JSON file with instruction, system_prompt, tools (or - for stdin)")
    ap.add_argument("--locked", default="configs/locked.json")
    ap.add_argument("--decider", choices=["llm_judge", "jev"], default="llm_judge")
    a = ap.parse_args(argv)
    if a.request == "-":
        payload = json.load(sys.stdin)
    else:
        with open(a.request, encoding="utf-8") as f:
            payload = json.load(f)
    gate = Gate.from_locked(a.locked, decider=a.decider)
    decision = gate.decide(payload["instruction"], payload.get("system_prompt", ""), payload.get("tools", []))
    print(json.dumps(asdict(decision), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

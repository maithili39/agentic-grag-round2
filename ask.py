"""Ask one question and watch the agent work, step by step.

    .venv/bin/python ask.py "<your question>"
    .venv/bin/python ask.py --json "..."      # also print the full answer record

Uses the same agent, tools and TigerGraph queries as run.sh. Its TigerGraph
calls are logged to logs/tigergraph_query_log_ask.jsonl.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from agentic.agent.agent import Agent, NoAnswer
from agentic.agent.tools import Tools
from agentic.config import LOG_DIR
from agentic.llm import LLM
from agentic.tg.client import TG, TigerGraphUnavailable

DIM, BOLD, CYAN, GREEN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[33m", "\033[0m"


def show(step: dict) -> None:
    n = f"{step['step']:>2}."
    if step.get("tigergraph"):
        params = {k: v for k, v in step["params"].items() if k != "qv" and v not in ("", [], 0, 9999)}
        print(f"{n} {CYAN}TigerGraph{RESET} {step['tool']} -> {BOLD}{step['query']}{RESET} "
              f"{DIM}{json.dumps(params, ensure_ascii=False)[:160]}{RESET}  "
              f"rows={step['rows']} {step['ms']:.0f}ms")
    elif "input_tokens" in step:
        req = step.get("requested")
        what = ("requests " + ", ".join(r["tool"] for r in req)) if req else (step.get("note") or "")
        print(f"{n} {YELLOW}LLM{RESET} {step['tool']}: {what}  "
              f"{DIM}in={step['input_tokens']} out={step['output_tokens']}{RESET} {step['ms']:.0f}ms")
    else:
        extra = step.get("notes") or step.get("model") or ""
        print(f"{n} {DIM}{step['tool']} {extra} {step['ms']:.0f}ms{RESET}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    tg = TG(log_path=LOG_DIR / "tigergraph_query_log_ask.jsonl")
    tg.set_log(tg.log_path)
    run_id = "ask-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    agent = Agent(tg, LLM(), Tools(tg), run_id)
    print(f"{BOLD}Q:{RESET} {args.question}\n")
    try:
        record = agent.answer("ask", args.question, observer=show)
    except (NoAnswer, TigerGraphUnavailable) as exc:
        raise SystemExit(f"\nNot answered, try again: {exc}") from None
    print(f"\n{GREEN}{BOLD}{record['status']}{RESET}: {record['answer']}")
    print(f"{DIM}{record['explanation']}{RESET}")
    print(f"citations: {', '.join(record['citations']) or '-'}")
    print(f"{DIM}tokens in={record['input_tokens']} out={record['output_tokens']}  "
          f"latency={record['latency_ms'] / 1000:.1f}s  steps={len(record['trace'])}{RESET}")
    if args.json:
        print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""The per-question trace: one entry per step, written as the step happens.

Step numbers are assigned here and nowhere else. Before a TigerGraph call the
step number is placed in the client's log context, so the query-log line and the
trace step carry the same question id, step number, timestamp and parameters.
"""
from __future__ import annotations

import time
from typing import Any

from agentic.llm import Completion
from agentic.tg.client import TG, QueryCall, now_iso


class Trace:
    def __init__(self, tg: TG, qid: str, run_id: str):
        self.tg = tg
        self.qid = qid
        self.run_id = run_id
        self.steps: list[dict[str, Any]] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.observer = None  # optional callable(step) for live display

    def _add(self, step: dict) -> dict:
        step = {"step": len(self.steps) + 1, **step}
        self.steps.append(step)
        if self.observer:
            self.observer(step)
        return step

    def tg_query(self, tool: str, query: str, params: dict) -> QueryCall:
        """Run one installed query as the next trace step."""
        n = len(self.steps) + 1
        self.tg.context = {"run_id": self.run_id, "qid": self.qid, "step": n, "tool": tool}
        try:
            call = self.tg.query(query, params)
        except Exception as exc:
            self._add({"tool": tool, "tigergraph": True, "query": query, "params": params,
                       "rows": 0, "ms": 0.0, "ts": now_iso(), "error": str(exc)[:300]})
            raise
        finally:
            self.tg.context = {}
        self._add({"tool": tool, "tigergraph": True, "query": query, "params": params,
                   "rows": call.rows, "ms": call.ms, "ts": call.ts})
        return call

    def llm(self, tool: str, completion: Completion, ts: str, **extra) -> dict:
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        step = {"tool": tool, "tigergraph": False, "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens, "ms": completion.ms, "ts": ts}
        if completion.throttled_ms:
            step["rate_limit_wait_ms"] = completion.throttled_ms
        step.update(extra)
        return self._add(step)

    def local(self, tool: str, started: float, ts: str, **extra) -> dict:
        """A step that runs in this process (query embedding, the answer check)."""
        return self._add({"tool": tool, "tigergraph": False,
                          "ms": round((time.perf_counter() - started) * 1000, 1), "ts": ts, **extra})

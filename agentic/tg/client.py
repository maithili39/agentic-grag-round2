"""The TigerGraph connection, and the query log the submission is checked against.

Every read the agent makes goes through `TG.query`, which runs one installed
GSQL query over RESTPP, counts the rows it returned, and appends one line to the
query log with the same timestamp, query name and parameters that the answer's
trace step records. Because both come from this one call, a trace step and its
log line cannot disagree.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyTigerGraph as tg
import requests

from agentic.config import TigerGraphSettings


class TigerGraphUnavailable(RuntimeError):
    """TigerGraph could not be reached. It says nothing about the corpus, so it stops the
    question instead of reading as an empty result."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def count_rows(result: Any) -> int:
    """Rows a query returned: the total length of every list or map it printed.

    One definition for every query, so "rows" in a trace step means the same
    thing whichever tool made the call. Scalars (a count, a maximum) are not rows.
    """
    total = 0
    for block in result or []:
        if not isinstance(block, dict):
            continue
        for value in block.values():
            if isinstance(value, (list, dict)):
                total += len(value)
    return total


@dataclass
class QueryCall:
    query: str
    params: dict
    result: list
    rows: int
    ms: float
    ts: str


class TG:
    """One connection per process; safe to share across threads."""

    def __init__(self, settings: TigerGraphSettings | None = None, log_path: Path | None = None):
        self.settings = s = settings or TigerGraphSettings.from_env()
        if s.secret:
            self.conn = tg.TigerGraphConnection(host=s.host, graphname=s.graph, gsqlSecret=s.secret,
                                                tgCloud=True)
            self.conn.getToken(s.secret)
        else:
            self.conn = tg.TigerGraphConnection(host=s.host, graphname=s.graph, username=s.username,
                                                password=s.password, restppPort=s.port, gsPort=s.port)
        self.log_path = log_path
        self._lock = threading.Lock()
        self.context: dict[str, Any] = {}

    def set_log(self, path: Path | None) -> None:
        self.log_path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def query(self, name: str, params: dict | None = None, *, timeout_ms: int = 60_000) -> QueryCall:
        params = params or {}
        ts = now_iso()
        started = time.perf_counter()
        status, error = "ok", ""
        try:
            result = self.conn.runInstalledQuery(name, params, timeout=timeout_ms)
        except Exception as exc:  # recorded, then re-raised for the tool to report
            status, error, result = "error", f"{type(exc).__name__}: {exc}"[:500], []
            if isinstance(exc, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
                raise TigerGraphUnavailable(error) from exc
            raise
        finally:
            ms = round((time.perf_counter() - started) * 1000, 1)
            rows = count_rows(result) if status == "ok" else 0
            self._log({"ts": ts, **self.context, "query": name, "params": params,
                       "rows": rows, "ms": ms, "status": status, **({"error": error} if error else {})})
        return QueryCall(name, params, result, rows, ms, ts)

    def _log(self, row: dict) -> None:
        if not self.log_path:
            return
        line = json.dumps(row, ensure_ascii=False, default=str)
        with self._lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # Administrative calls used by the loader; not part of answering.
    def gsql(self, text: str) -> str:
        return self.conn.gsql(text)

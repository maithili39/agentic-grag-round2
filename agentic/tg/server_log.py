"""TigerGraph's own record of the queries a run made: the RESTPP server log.

    python -m agentic.tg.server_log submission/

For each logs/run_<set>.json in the directory, the RESTPP request lines
(`RawRequest`, `ReturnResult`) of installed-query calls made between the run's
start and end are copied from the local container's log to
logs/tigergraph_restpp_<set>.log. Each line carries TigerGraph's UTC timestamp,
the query name, its time and the size of its result, so it can be set beside
logs/tigergraph_query_log_<set>.jsonl, the client's log with the same calls and
the timestamps the answers' traces record. It reports how many client-logged
calls it finds in the server log (same query, within two seconds). Runs that
overlap in time share their window, so release runs are made one after another.

The local Community Edition container only (docker-compose.yml); a TigerGraph
Cloud workspace keeps its own logs.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

CONTAINER = "tg-round2"
LOG_GLOB = "/home/tigergraph/tigergraph/log/restpp/INFO.*"
# I1202 15:38:56.218961  4861 handler.cpp:812] RawRequest|...|POST|/query/OlympicsR2/vocabulary|...
_LINE = re.compile(r"^I(\d{2})(\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d+) .*\] (RawRequest|ReturnResult)\|.*/query/")
MARGIN = timedelta(seconds=5)
MATCH_WITHIN = timedelta(seconds=2)
_QUERY = re.compile(r"/query/[^/|]+/([^|?]+)")


def line_time(line: str, year: int) -> datetime | None:
    m = _LINE.match(line)
    if not m:
        return None
    month, day, hh, mm, ss, frac = (int(x) for x in m.groups()[:6])
    return datetime(year, month, day, hh, mm, ss, int(str(frac)[:6].ljust(6, "0")), tzinfo=UTC)


def select(lines: list[str], start: datetime, end: datetime) -> list[str]:
    """The query request and result lines logged between start and end (UTC)."""
    out = []
    for line in lines:
        t = line_time(line, start.year)
        if t is not None and start - MARGIN <= t <= end + MARGIN:
            out.append(line.rstrip("\n"))
    return out


def match(client: list[dict], server: list[str], year: int) -> int:
    """How many client calls have their own server request: the same query, logged
    within MATCH_WITHIN of the client's timestamp (each server line used once)."""
    requests = [(line_time(x, year), _QUERY.search(x).group(1)) for x in server
                if "RawRequest" in x and _QUERY.search(x)]
    used: set[int] = set()
    found = 0
    for call in client:
        ts = datetime.fromisoformat(call["ts"].replace("Z", "+00:00"))
        best = min(((abs(t - ts), i) for i, (t, q) in enumerate(requests)
                    if i not in used and q == call["query"] and abs(t - ts) <= MATCH_WITHIN), default=None)
        if best is not None:
            used.add(best[1])
            found += 1
    return found


def server_lines(container: str = CONTAINER) -> list[str]:
    cmd = ["docker", "exec", container, "bash", "-c", f"cat {LOG_GLOB}"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--container", default=CONTAINER)
    args = ap.parse_args()
    logs = args.submission / "logs"
    lines = server_lines(args.container)
    for manifest in sorted(logs.glob("run_*.json")):
        name = manifest.stem.removeprefix("run_")
        runs = json.loads(manifest.read_text())["runs"]
        kept: list[str] = []
        for run in runs:
            start = datetime.fromisoformat(run["started_at"])
            end = datetime.fromisoformat(run["finished_at"])
            kept += select(lines, start, end)
        out = logs / f"tigergraph_restpp_{name}.log"
        out.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        client_path = logs / f"tigergraph_query_log_{name}.jsonl"
        client = [json.loads(x) for x in client_path.open(encoding="utf-8")] if client_path.exists() else []
        year = datetime.fromisoformat(runs[0]["started_at"]).year if runs else datetime.now(UTC).year
        found = match(client, kept, year)
        n_server = sum("RawRequest" in x for x in kept)
        print(f"{name}: {found} of {len(client)} client-logged calls found in TigerGraph's RESTPP log "
              f"(same query, within {MATCH_WITHIN.seconds}s); {n_server} requests in the run's window "
              f"-> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

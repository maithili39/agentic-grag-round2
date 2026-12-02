"""TigerGraph's RESTPP log beside the client's query log (agentic/tg/server_log.py). No container."""
from __future__ import annotations

from datetime import UTC, datetime

from agentic.tg.server_log import line_time, match, select

LINES = [
    "I1202 15:52:20.502038  4857 handler.cpp:812] RawRequest|,1.RESTPP_1_1.1.N,NNN,0,0,0,0,S,"
    "|POST|/query/OlympicsR2/vocabulary|async = 0|payload_data.size() = 0|api = v2",
    "I1202 15:52:20.573575  4858 requestrecord.cpp:640] ReturnResult|0|72ms|GPE_1_1|1.RESTPP_1_1.1.N"
    "|user:|/query/OlympicsR2/vocabulary|7057",
    "I1202 15:52:24.290000  4857 handler.cpp:812] RawRequest|,2.RESTPP_1_1.2.N,NNN,0,0,0,0,S,"
    "|POST|/query/OlympicsR2/repeat_medalists|async = 0|payload_data.size() = 0|api = v2",
    "I1202 15:52:24.100000  4857 handler.cpp:812] RawRequest|,3.RESTPP_1_1.3.N,NNN,0,0,0,0,S,|GET|/version|api = v2",
    "I1202 18:00:00.000000  4857 handler.cpp:812] RawRequest|,4.RESTPP_1_1.4.N,NNN,0,0,0,0,S,"
    "|POST|/query/OlympicsR2/find_events|async = 0|payload_data.size() = 0|api = v2",
]
START = datetime(2026, 12, 2, 15, 52, 12, tzinfo=UTC)
END = datetime(2026, 12, 2, 15, 53, 0, tzinfo=UTC)


def test_lines_are_read_as_utc_times_and_only_query_calls_kept():
    assert line_time(LINES[0], 2026) == datetime(2026, 12, 2, 15, 52, 20, 502038, tzinfo=UTC)
    kept = select(LINES, START, END)
    assert len(kept) == 3  # two vocabulary lines and one query request: not /version, not outside the run
    assert all("/query/" in x for x in kept)


def test_each_client_call_is_matched_to_its_own_server_request():
    kept = select(LINES, START, END)
    client = [{"ts": "2026-12-02T15:52:20.491Z", "query": "vocabulary"},
              {"ts": "2026-12-02T15:52:24.280Z", "query": "repeat_medalists"},
              {"ts": "2026-12-02T15:52:24.281Z", "query": "repeat_medalists"},  # one request: matched once
              {"ts": "2026-12-02T15:52:40.000Z", "query": "find_events"}]       # no request at that time
    assert match(client, kept, 2026) == 2

"""Agent-side behaviour that needs neither TigerGraph nor an LLM."""
from __future__ import annotations

from agentic.agent.agent import Agent
from agentic.agent.tools import RESULT_CHARS, Tools, _join_chunks, _rows, _snippet
from agentic.agent.trace import Trace
from agentic.eval.metrics import summarise
from agentic.tg.client import count_rows


def test_rows_strip_projection_prefix_and_accumulator_sign():
    result = [{"events": [{"v_id": "Q1", "v_type": "Event",
                           "attributes": {"Out.title": "T", "Out.@key": 3}}]}]
    assert _rows(result, "events") == [{"id": "Q1", "title": "T", "key": 3}]


def test_count_rows_counts_lists_and_maps_not_scalars():
    assert count_rows([{"matched": 8}, {"events": [1, 2, 3]}, {"groups": {"a": [1], "b": [2]}}]) == 5


def test_join_chunks_drops_the_overlap():
    a = "The quick brown fox jumps over the lazy dog and keeps running far away"
    b = "jumps over the lazy dog and keeps running far away into the forest"
    assert _join_chunks([a, b]) == a + " into the forest"


def test_snippet_finds_folded_term():
    text = "x" * 500 + " Bjørndalen won " + "y" * 500
    assert "Bjørndalen" in _snippet(text, "bjorndalen")


class _FakeTG:
    def __init__(self):
        self.context = {}


def _agent_with_trace():
    agent = Agent.__new__(Agent)
    return agent, Trace(_FakeTG(), "q1", "run")


def test_answer_check_drops_unseen_citations_and_normalises_status():
    agent, trace = _agent_with_trace()
    final = {"status": "Answered", "answer": "X", "explanation": "e", "citations": ["Q1", "[Q2]", "Q9"]}
    out = agent._finalise("q1", final, ["Q1", "Q2"], trace)
    assert out["status"] == "answered" and out["citations"] == ["Q1", "Q2"]
    assert trace.steps[-1]["tool"] == "answer_check"


def test_answer_check_expands_shortened_citations_and_fills_a_missing_explanation():
    from agentic.agent.agent import parse_final
    out = parse_final("STATUS: answered\nANSWER: Carson Velodrome.\nCITATIONS: [S005], S030, S9, Q12")
    assert out["citations"] == ["S005", "S030", "S9", "Q12"] and out["explanation"] == ""
    agent, trace = _agent_with_trace()
    # S005 and S030 each end exactly one returned id; S9 none; Q12 none (Q123 is a different id)
    record = agent._finalise("q1", out, ["SYN-LA28-S005", "SYN-LA28-S030", "SYN-LA28-S090", "Q123"], trace)
    assert record["citations"] == ["SYN-LA28-S005", "SYN-LA28-S030"]
    assert record["explanation"] == "The answer rests on the cited records: SYN-LA28-S005, SYN-LA28-S030."
    notes = " ".join(trace.steps[-1]["notes"])
    assert "expanded" in notes and "'S9'" in notes and "no explanation" in notes
    # a tail shared by two returned ids is ambiguous, so it is dropped
    record = agent._finalise("q1", {**out, "citations": ["S005"]}, ["SYN-LA28-S005", "X-S005"], trace)
    assert record["citations"] == []


def test_answer_check_refuses_an_answer_with_no_evidence():
    agent, trace = _agent_with_trace()
    out = agent._finalise("q1", {"status": "answered", "answer": "Usain Bolt", "citations": []}, [], trace)
    assert out["status"] == "not_in_corpus" and out["answer"] == "not_in_corpus"


class _MedalsTG(_FakeTG):
    """Answers athlete_medals with one individual and one team medal."""

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        medal = {"athlete_id": "a1", "title": "T", "sport": "Gymnastics", "noc": "AAA", "team_size": 1,
                 "team_event": False}
        result = [{"athletes": [{"v_id": "a1", "attributes": {"name": "Ann Example"}}]},
                  {"medals": [{**medal, "event_id": "E1", "event_year": 2016, "event_name": "Women's floor",
                               "colour": "gold"},
                              {**medal, "event_id": "E2", "event_year": 2016, "event_name": "Women's team",
                               "colour": "gold", "team_size": 5, "team_event": True}]},
                  {"placings": []}, {"athletes_matched": 1}, {"source_records": []}]
        return QueryCall(name, params, result, 2, 1.0, "t")


def test_athlete_medals_states_the_team_rule_instead_of_inviting_a_second_call():
    tools = Tools(_MedalsTG())
    out = tools.t_athlete_medals(Trace(tools.tg, "q1", "run"), name="Ann Example")
    assert "Women's floor" in out.text and "Women's team" not in out.text
    assert "only for a question that names team or relay events" in out.text
    assert out.doc_ids == ["E1"]
    team = tools.t_athlete_medals(Trace(tools.tg, "q1", "run"), name="Ann Example", include_team=True)
    assert "Women's team" in team.text and team.doc_ids == ["E1", "E2"]


class _YearsTG(_FakeTG):
    """athlete_medals with medals in 1996 and 2016, filtered by the query's years as the real one is."""

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        medal = {"athlete_id": "a1", "title": "T", "sport": "Rowing", "noc": "AAA", "team_size": 1,
                 "team_event": False, "colour": "gold", "event_name": "Single sculls"}
        medals = [{**medal, "event_id": f"E{y}", "event_year": y} for y in (1996, 2016)
                  if params["year_from"] <= y <= params["year_to"]]
        result = [{"athletes": [{"v_id": "a1", "attributes": {"name": "Ann Example"}}]}, {"medals": medals},
                  {"placings": []}, {"athletes_matched": 1}, {"source_records": []}]
        return QueryCall(name, params, result, len(medals), 1.0, "t")


def test_a_year_filter_says_what_it_left_out():
    tools = Tools(_YearsTG())
    trace = Trace(tools.tg, "q1", "run")
    out = tools.t_athlete_medals(trace, name="Ann Example", year_from=2000, year_to=2028)
    assert "2016" in out.text and out.doc_ids == ["E2016"]
    assert "NOT in this list, outside the years asked for (2000-2028): 1 more medal(s), in 1996" in out.text
    assert [s["params"]["year_from"] for s in trace.steps if s["tigergraph"]] == [2000, 0]  # both calls logged
    whole = tools.t_athlete_medals(Trace(tools.tg, "q1", "run"), name="Ann Example")
    assert "NOT in this list" not in whole.text and whole.doc_ids == ["E1996", "E2016"]


class _EmptyTG(_FakeTG):
    def query(self, name, params):
        from agentic.tg.client import QueryCall
        return QueryCall(name, params, [{"events": []}], 0, 1.0, "t")


def test_an_empty_games_says_the_corpus_lacks_it_not_that_nothing_happened():
    tools = Tools(_EmptyTG())
    params = {"sport": "boxing", "season": "Summer", "year_from": 2008, "year_to": 2008,
              "name_words": ["light", "flyweight"], "noc": ""}
    out = tools._no_events(Trace(tools.tg, "q1", "run"), params)
    assert out.status == "empty" and "no event article at all" in out.text
    assert "not that the event was not held" in out.text


def test_unknown_sport_is_an_error_listing_real_sports():
    tools = Tools.__new__(Tools)
    tools.sports = {"athletics": "Athletics", "judo": "Judo"}
    assert tools._sport("Judo") == "judo"
    try:
        tools._sport("Quidditch")
    except ValueError as exc:
        assert "Athletics" in str(exc)
    else:
        raise AssertionError("expected an error")


def test_metrics_recompute_from_answer_rows():
    rows = [
        {"qid": "a", "status": "answered", "input_tokens": 100, "output_tokens": 10, "latency_ms": 1000,
         "trace": [{"tool": "plan", "tigergraph": False, "input_tokens": 100, "output_tokens": 10},
                   {"tool": "find_events", "tigergraph": True}]},
        {"qid": "b", "status": "not_in_corpus", "input_tokens": 50, "output_tokens": 5, "latency_ms": 3000,
         "trace": [{"tool": "plan", "tigergraph": False, "input_tokens": 50, "output_tokens": 5}]},
    ]
    m = summarise(rows)
    assert m["tokens_per_question_avg"] == 82.5
    assert m["latency_ms_p50"] == 2000.0
    assert m["answers_with_tigergraph_step"] == 1
    assert m["not_in_corpus_answers"] == 1
    assert m["total_run_time_s"] == 4.0


def test_final_answer_parser_reads_labelled_text_and_markdown():
    from agentic.agent.agent import parse_final
    out = parse_final("**STATUS:** partial\n**ANSWER:** 2004 Keiji Suzuki; 2008 missing\n"
                      "EXPLANATION: event_history.\nCITATIONS: [Q3811000], SYN-LA28-S011")
    assert out == {"status": "partial", "answer": "2004 Keiji Suzuki; 2008 missing",
                   "explanation": "event_history.", "sources": "", "citations": ["Q3811000", "SYN-LA28-S011"]}
    assert parse_final("I think the answer is Bob.") is None


def test_sources_that_disagree_become_part_of_the_answer():
    from agentic.agent.agent import parse_final, with_sources
    out = parse_final("STATUS: answered\nANSWER: No; it was held at Carson Velodrome (signed 1 July).\n"
                      "SOURCES:\n- [S005] tourism site, 27 July: repeats the superseded 15 June draft [S037]\n"
                      "- [S037] planning draft, 15 June: provisional, replaced by the 1 July assignment\n"
                      "EXPLANATION: evidence.\nCITATIONS: S005, S037, S030")
    assert "repeats the superseded 15 June draft" in out["sources"]
    agent, trace = _agent_with_trace()
    record = agent._finalise("q1", out, ["S005", "S037", "S030"], trace)
    assert record["answer"].startswith("No; it was held at Carson Velodrome")
    assert "Other sources: [S005] tourism site, 27 July: repeats" in record["answer"]
    assert "; [S037] planning draft" in record["answer"]
    # a placeholder adds nothing, and a declined answer stays not_in_corpus
    assert with_sources("Japan", "none") == "Japan" and with_sources("Japan", "") == "Japan"
    nic = agent._finalise("q1", {**out, "status": "not_in_corpus"}, ["S005"], trace)
    assert nic["answer"] == "not_in_corpus"


def test_call_parser_tolerates_common_shapes():
    from agentic.agent.agent import parse_calls
    assert parse_calls({"calls": [{"tool": "find_events", "args": {"year": 2024}}]}) == \
        [{"tool": "find_events", "args": {"year": 2024}}]
    assert parse_calls({"name": "games_step", "arguments": '{"year": 2024}'}) == \
        [{"tool": "games_step", "args": {"year": 2024}}]


def test_a_repeated_call_is_answered_from_its_earlier_result_not_run_again():
    import json as _json

    from agentic.agent.agent import call_key
    from agentic.agent.tools import ToolOutput
    from agentic.llm import Completion

    assert call_key({"tool": "find_events", "args": {"year": 2024, "event": None, "sport": "Judo"}}) == \
        call_key({"tool": "find_events", "args": {"sport": "Judo", "year": 2024}})
    call = {"tool": "find_events", "args": {"sport": "Judo", "year": 2024}}
    replies = [
        Completion("", 10, 1, 1.0, 0, "tool_calls", [{"id": "1", "name": "query_graph",
                                                      "arguments": _json.dumps({"calls": [call]})}]),
        Completion("", 10, 1, 1.0, 0, "tool_calls", [{"id": "2", "name": "query_graph",
                                                      "arguments": _json.dumps({"calls": [call]})}]),
        Completion("STATUS: answered\nANSWER: Japan\nEXPLANATION: e\nCITATIONS: Q1", 10, 1, 1.0, 0, "stop"),
    ]

    class LLM:
        def complete(self, messages, **_):
            return replies.pop(0)

    class FakeTools:
        sports = {"judo": "Judo"}
        runs = 0

        def vocabulary_text(self):
            return ""

        def run(self, name, args, trace):
            FakeTools.runs += 1
            return ToolOutput("[Q1] Judo 2024", ["Q1"])

    agent = Agent(_FakeTG(), LLM(), FakeTools(), "run")
    record = agent.answer("q1", "Which nation won the most judo golds in 2024?")
    assert FakeTools.runs == 1 and record["answer"] == "Japan"
    repeat = [s for s in record["trace"] if s["tool"] == "repeat_call"]
    assert len(repeat) == 1 and repeat[0]["same_as_round"] == 1 and not repeat[0]["tigergraph"]


class _SearchTG(_FakeTG):
    """Eight documents contain the rare word; similar passages crowd the fused ranking."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        result = []
        if name == "text_search":
            result = [{"chunks": [{"v_id": f"W{i:02d}:0", "attributes": {
                "doc_id": f"W{i:02d}", "title": f"Doc {i}", "kind": "film", "text": "about a zyx here", "hits": 1}}
                for i in range(self.n)]}]
        return QueryCall(name, params, result, self.n, 1.0, "t")


def _search(n):
    tools = Tools(_SearchTG(n))
    similar = [{"id": f"S{i}:0", "doc_id": f"S{i}", "title": "Similar", "kind": "other", "text": "t"} for i in range(8)]
    tools._vector = lambda *a: (similar, {h["id"]: 0.5 for h in similar})
    return tools.t_text_search(Trace(tools.tg, "q1", "run"), terms=["zyx"])


def test_every_document_with_the_words_is_shown_when_there_are_few():
    assert {f"W{i:02d}" for i in range(8)} <= set(_search(8).doc_ids)
    many = _search(40)  # a common word keeps the short ranked list and says there is more
    assert len(many.doc_ids) == 6 and "more document(s) contain every word" in many.text


class _RecordsTG(_FakeTG):
    """Two records about one event; only the first names the athlete."""

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        rows = [("R1", "The register lists Ann Example."), ("R2", "This feed carries one athlete per medal.")]
        if params.get("athlete_words"):
            rows = rows[:1]
        result = [{"records": [{"v_id": i, "attributes": {"title": i, "body": body, "publisher": "P",
                                                          "published_utc": i, "about": ["E1 = Event"]}}
                               for i, body in rows]}] if name == "sources" else []
        return QueryCall(name, params, result, len(rows), 1.0, "t")


def test_records_for_an_athlete_include_the_events_records_that_do_not_name_them():
    tools = Tools(_RecordsTG())
    tools._resolution_block = lambda *a: ("", [])
    out = tools.t_source_records(Trace(tools.tg, "q1", "run"), athlete="Ann Example")
    assert "1 other record(s) about the same event(s)" in out.text and "one athlete per medal" in out.text
    assert out.doc_ids == ["R1", "R2"]
    event = tools.t_source_records(Trace(tools.tg, "q1", "run"), event_id="E1")
    assert "other record(s)" not in event.text and event.doc_ids == ["R1", "R2"]


class _ResultTG(_FakeTG):
    """Answers every query with one fixed result."""

    def __init__(self, result):
        super().__init__()
        self.result = result

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        return QueryCall(name, params, self.result, 1, 1.0, "t")


def _events(nations: list[int]) -> list[dict]:
    """A find_events result with one event per nations figure."""
    rows = [{"v_id": f"E{i:02}", "attributes": {
        "title": f"Example sport at the 2024 Summer Olympics – Event {i:02}", "event_name": f"Event {i:02}",
        "year": 2024, "venue": "A long venue name " * 8, "nations": n, "gold": f"Winner {i:02}"}}
        for i, n in enumerate(nations)]
    return [{"matched": len(rows)}, {"with_value": len(rows)}, {"events": rows}]


def test_a_long_event_list_is_shortened_not_cut():
    tools = Tools(_ResultTG(_events([10] * 48)))
    out = tools.t_find_events(Trace(tools.tg, "q1", "run"), year=2024)
    assert "short form" in out.text and len(out.text) <= RESULT_CHARS
    assert all(f"[E{i:02}]" in out.text for i in range(48)) and len(out.doc_ids) == 48


def test_every_event_tied_for_first_is_shown_whatever_the_limit():
    result = _events([5, 9, 5, 5])
    for rows in (result, [*result[:2], {"events": result[2]["events"][::-1]}]):  # in either order from TigerGraph
        tools = Tools(_ResultTG(rows))
        out = tools.t_find_events(Trace(tools.tg, "q1", "run"), year=2024, sort_by="nations", limit=1)
        assert out.doc_ids == ["E00", "E02", "E03"] and "lowest nations = 5 (3 event(s))" in out.text


def test_a_medal_table_names_every_nation():
    groups = {f"N{i:02}": [f"E{i:02}|gold"] for i in range(45)}
    tools = Tools(_ResultTG([{"events_scanned": 45}, {"groups": groups}, {"names": {}}, {"events": []}]))
    out = tools.t_medal_table(Trace(tools.tg, "q1", "run"), year=2024)
    assert all(f"{noc}: 1" in out.text for noc in groups)

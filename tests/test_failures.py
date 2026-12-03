"""A failed attempt is not an answer, and an answer rests on documents the model was shown."""
from __future__ import annotations

import json

import pytest
import requests

from agentic import run as runner
from agentic.agent import agent as agent_module
from agentic.agent.agent import Agent, NoAnswer
from agentic.agent.tools import ToolOutput, Tools
from agentic.agent.trace import Trace
from agentic.eval.results import agreement
from agentic.llm import Completion
from agentic.tg.client import TG, TigerGraphUnavailable


class _TG:
    context: dict = {}


def _text(text: str) -> Completion:
    return Completion(text, 10, 1, 1.0, 0, "stop")


def _query() -> Completion:
    call = {"calls": [{"tool": "text_search", "args": {"terms": ["x"]}}]}
    return Completion("", 10, 1, 1.0, 0, "tool_calls",
                      [{"id": "1", "name": "query_graph", "arguments": json.dumps(call)}])


class _LLM:
    """Replies in order, then repeats the last one; keeps every prompt."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, messages, **_):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class _Tools:
    sports = {"judo": "Judo"}

    def __init__(self, text="[Q1] Judo 2024", ids=("Q1",)):
        self.out = ToolOutput(text, list(ids))

    def vocabulary_text(self):
        return ""

    def run(self, name, args, trace):
        return self.out


def _answer(llm, tools=None):
    return Agent(_TG(), llm, tools or _Tools(), "run").answer("q1", "Who won?")


def test_an_attempt_without_an_answer_is_an_error_not_a_claim_about_the_corpus():
    llm = _LLM(_text("I think I should look further."))
    with pytest.raises(NoAnswer):
        _answer(llm)


def test_a_second_attempt_can_answer_and_keeps_the_first_ones_tokens(monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_REJECTED", 0)
    unreadable = [_query()] * 4 + [_text("no labels here")]
    record = _answer(_LLM(*unreadable, _query(), _text("STATUS: answered\nANSWER: Japan\nEXPLANATION: e\nCITATIONS: Q1")))
    assert record["status"] == "answered" and record["answer"] == "Japan"
    assert record["input_tokens"] == sum(s.get("input_tokens", 0) for s in record["trace"]) >= 70
    assert [s["step"] for s in record["trace"]] == list(range(1, len(record["trace"]) + 1))


def test_an_answer_citing_nothing_it_was_shown_is_asked_for_its_documents_once():
    llm = _LLM(_query(), _text("STATUS: answered\nANSWER: Japan\nEXPLANATION: e\nCITATIONS: Q99"),
               _text("STATUS: answered\nANSWER: Japan\nEXPLANATION: e\nCITATIONS: Q1"))
    record = _answer(llm)
    assert record["citations"] == ["Q1"] and "cited no document" in llm.prompts[2]


def test_an_answer_no_shown_document_supports_is_not_kept():
    llm = _LLM(_query(), _text("STATUS: answered\nANSWER: Japan\nEXPLANATION: e\nCITATIONS: Q99"))
    record = _answer(llm)
    assert record["status"] == "not_in_corpus" and record["citations"] == []


def test_a_document_cut_from_a_long_result_cannot_be_cited(monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_RESULT_CHARS", 40)
    tools = _Tools("[Q1] first" + " filler" * 20 + " [Q2] last", ("Q1", "Q2"))
    record = _answer(_LLM(_query(), _text("STATUS: answered\nANSWER: A\nEXPLANATION: e\nCITATIONS: Q1, Q2")), tools)
    assert record["citations"] == ["Q1"] and record["evidence_doc_ids"] == ["Q1"]


def test_an_unreachable_database_stops_the_question(tmp_path):
    tg = TG.__new__(TG)
    tg.context, tg.log_path = {}, None

    class Conn:
        def runInstalledQuery(self, *_, **__):  # noqa: N802 (pyTigerGraph's name)
            raise requests.ConnectionError("refused")

    tg.conn = Conn()
    with pytest.raises(TigerGraphUnavailable):
        Tools(tg).run("person_info", {"name": "Ann Example"}, Trace(tg, "q1", "run"))


def test_a_run_adds_only_to_answers_made_the_same_way():
    run = {k: 1 for k in runner.SAME}
    assert runner.cannot_resume([dict(run)], run) == ""
    assert "git_commit changed" in runner.cannot_resume([{**run, "git_commit": 2}], run)
    assert "no run record" in runner.cannot_resume([], run)


def test_status_and_citations_are_reported_apart_from_accuracy(tmp_path):
    rows = [{"status": "answered", "expected_status": "partial", "citation_recall": 0.5, "citation_precision": 1.0},
            {"status": "answered", "expected_status": "answered", "citation_recall": 1.0, "citation_precision": None}]
    (tmp_path / "judge_public.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = agreement(tmp_path)
    assert "1 of 2 questions" in text and "75% of the key's documents" in text and "100% of cited" in text

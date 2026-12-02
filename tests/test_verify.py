"""The status check (agent/verify.py) and tool arguments as meant (tools.unnest).

No TigerGraph and no LLM: the model's verdict is a fixed fake reply.
"""
from __future__ import annotations

import json

from agentic.agent import verify
from agentic.agent.agent import Agent
from agentic.agent.tools import unnest
from agentic.agent.trace import Trace

OPEN = "incident_duration · pause: NOT ESTABLISHED by any record — [S5] operations (official record)"


def test_the_check_runs_on_every_answered_or_partial_draft():
    assert verify.needs_check({"status": "partial"}, [])
    assert verify.needs_check({"status": "answered"}, [f"Resolved evidence:\n{OPEN}"])
    # an ordinary article that lacks the asked figure carries no open-fact marker
    assert verify.needs_check({"status": "answered"}, ["venue: = Hall A — [E1] event article"])
    assert not verify.needs_check({"status": "not_in_corpus"}, [OPEN])
    assert verify.open_facts([OPEN, OPEN + "\nother"]) == [OPEN]


def test_each_verdict_sets_the_status_it_implies():
    final = {"status": "answered", "answer": "No official duration was recorded; estimates say 11 and 14 minutes.",
             "explanation": "Read the operations log."}
    none, note = verify.apply_verdict(final, "none")
    assert none["status"] == "not_in_corpus" and "11 and 14 minutes" in none["explanation"] and note
    assert verify.apply_verdict(final, "part")[0]["status"] == "partial"
    assert verify.apply_verdict(final, "yes_no") == (final, "")
    assert verify.apply_verdict(final, "value") == (final, "")
    assert verify.apply_verdict({**final, "status": "partial"}, "part")[1] == ""


class _FakeTG:
    context: dict = {}


class _VerdictLLM:
    def __init__(self, verdict):
        self.verdict, self.prompts = verdict, []

    def complete(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        verdict = self.verdict

        class C:
            text = json.dumps({"verdict": verdict, "why": "test"})
            input_tokens, output_tokens, ms, throttled_ms = 40, 5, 1.0, 0

            def json(self):
                return json.loads(self.text)
        return C()


def _agent(verdict):
    agent = Agent.__new__(Agent)
    agent.llm = _VerdictLLM(verdict)
    return agent


def test_the_agent_records_the_check_as_an_llm_step_and_applies_it():
    agent, trace = _agent("none"), Trace(_FakeTG(), "q1", "run")
    final = {"status": "answered", "answer": "No official duration was recorded.", "explanation": "e",
             "citations": ["S5"]}
    out = agent._status_check("How long was the official pause?", final, [OPEN], trace)
    assert out["status"] == "not_in_corpus"
    step = trace.steps[-1]
    assert step["tool"] == "status_check" and step["verdict"] == "none" and step["input_tokens"] == 40
    assert trace.input_tokens == 40 and OPEN not in agent.llm.prompts[0]  # the draft is judged, not the evidence
    record = agent._finalise("q1", out, ["S5"], trace)
    assert record["status"] == "not_in_corpus" and record["answer"] == "not_in_corpus"


def test_the_check_sees_how_the_draft_got_its_figure():
    # A figure worked out by the model itself is said in the explanation, not the answer.
    agent, trace = _agent("none"), Trace(_FakeTG(), "q1", "run")
    final = {"status": "answered", "answer": "25 nations took part.",
             "explanation": "No nations figure is stated; counting the distinct NOCs in the results table gives 25."}
    out = agent._status_check("How many nations took part?", final, [], trace)
    assert "counting the distinct NOCs" in agent.llm.prompts[0] and "worked out itself" in agent.llm.prompts[0]
    assert out["status"] == "not_in_corpus" and "25 nations" in out["explanation"]


def test_a_yes_no_answer_beside_an_open_fact_keeps_its_status():
    agent, trace = _agent("yes_no"), Trace(_FakeTG(), "q1", "run")
    final = {"status": "answered", "answer": "No: the missing log entry does not prove there was no pause."}
    assert agent._status_check("Does the missing entry prove there was no pause?", final, [OPEN], trace) == final


def test_nested_tool_arguments_are_lifted_into_the_call():
    params = {"event_id", "sport", "year", "event", "focus"}
    nested = {"event_id": None, "event": {"event": "women's triple jump", "sport": "Athletics", "year": 2028},
              "focus": "podium"}
    assert unnest(nested, params) == {"event": "women's triple jump", "sport": "Athletics", "year": 2028,
                                      "focus": "podium"}
    # a top-level value wins over a nested one; a dict that is not a call is left for the tool to refuse
    assert unnest({"sport": "Judo", "event": {"sport": "Boxing", "event": "x"}}, params) == {"sport": "Judo",
                                                                                              "event": "x"}
    assert unnest({"event": {"colour": "red"}}, params) == {"event": {"colour": "red"}}

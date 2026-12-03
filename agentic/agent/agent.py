"""The agent loop: plan, act on TigerGraph, evaluate, answer.

    plan        the model reads the question and calls `query_graph` with every
                tool call it expects to need (one LLM call)
    act         the calls run against TigerGraph, each query a trace step
    evaluate    the model reads the results and either calls `query_graph`
                again or calls `final_answer`
    check       a deterministic step keeps only citations the tools actually
                returned and refuses an "answered" status with no evidence

The model gathers evidence through one function, `query_graph(calls)`, and
signals that it is done by replying with the answer as labelled text (STATUS,
ANSWER, EXPLANATION, CITATIONS). At most MAX_LLM_CALLS model calls are made; on
the last one no function is offered, so every question ends with an answer or
an explicit statement of what is missing.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from agentic.agent import verify
from agentic.agent.prompt import FORCE_FINAL, RESULTS_TAIL, system_prompt
from agentic.agent.tools import TOOL_NAMES, Tools
from agentic.agent.trace import Trace
from agentic.config import AgentBudget
from agentic.llm import LLM, TOO_LARGE
from agentic.tg.client import TG, now_iso

MAX_LLM_CALLS = 5          # model calls that produced a function call
MAX_REJECTED = 4           # extra attempts for generations the provider rejected
REJECTED = "no usable call or answer in the reply (or rejected by the provider); retried with the next seed"
MAX_CALLS_PER_ROUND = 5
# Tool output carried into one call (config.AgentBudget): on Groq's free tier a
# request's input plus output cap must stay under 8,000 tokens; the system prompt
# is about 2,400 tokens and the output cap 2,000, which leaves about 12,000
# characters. A provider without that cap is given more through the settings.
_BUDGET = AgentBudget.from_env()
MAX_RESULT_CHARS = _BUDGET.result_chars
EVIDENCE_CHARS = _BUDGET.evidence_chars
STATUSES = ("answered", "partial", "not_in_corpus")
ATTEMPTS = 2               # fresh starts on a question whose attempt ended without an answer
_DOC_ID = re.compile(r"[A-Za-z][A-Za-z0-9-]*\d")  # anything shaped like a document id


class NoAnswer(RuntimeError):
    """The model gave no readable answer. That says nothing about the corpus, so it is
    a failed attempt to run again, never a not_in_corpus answer."""


QUERY_GRAPH = {"type": "function", "function": {
    "name": "query_graph",
    "description": "Run graph tools (see the TOOLS list) against TigerGraph. All calls run together; "
                   "a call cannot use ids from another call in the same batch.",
    "parameters": {"type": "object", "properties": {"calls": {
        "type": "array", "maxItems": MAX_CALLS_PER_ROUND,
        "items": {"type": "object", "properties": {
            "tool": {"type": "string", "enum": TOOL_NAMES},
            "args": {"type": "object"}}, "required": ["tool", "args"]}}},
        "required": ["calls"]}}}

def parse_calls(obj: dict) -> list[dict]:
    """Graph tool calls from `query_graph` arguments, tolerating common shapes."""
    raw = obj.get("calls", obj.get("tool_calls"))
    if raw is None and ("tool" in obj or "name" in obj):
        raw = [obj]
    if isinstance(raw, dict):
        raw = [raw]
    calls = []
    for c in raw or []:
        if not isinstance(c, dict):
            continue
        if isinstance(c.get("function"), dict):
            c = c["function"]
        name = c.get("tool") or c.get("name")
        args = c.get("args", c.get("arguments", c.get("parameters", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name:
            calls.append({"tool": str(name), "args": args if isinstance(args, dict) else {}})
    return calls


_LABEL = re.compile(r"^\s*\**\s*(STATUS|ANSWER|SOURCES|EXPLANATION|CITATIONS)\s*\**\s*:\s*\**", re.I | re.M)


def parse_final(text: str) -> dict | None:
    """The labelled plain-text final answer (STATUS/ANSWER/EXPLANATION/CITATIONS)."""
    if not text:
        return None
    marks = list(_LABEL.finditer(text))
    fields: dict[str, str] = {}
    for m, nxt in zip(marks, marks[1:] + [None], strict=False):
        fields.setdefault(m.group(1).lower(), text[m.end(): nxt.start() if nxt else len(text)].strip())
    if "status" not in fields or "answer" not in fields:
        try:
            obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return None
        obj = obj.get("final", obj) if isinstance(obj, dict) else {}
        return obj if isinstance(obj, dict) and "status" in obj else None
    status = re.sub(r"[^a-z_]", "", fields["status"].lower().replace(" ", "_").split("|")[0])
    # every id-like token: the model sometimes shortens an id ("S005"), which the
    # answer check expands against the ids the tools returned
    cites = re.findall(r"[A-Za-z][A-Za-z0-9-]*\d", fields.get("citations", ""))
    return {"status": status, "answer": fields["answer"], "explanation": fields.get("explanation", ""),
            "sources": fields.get("sources", ""), "citations": cites}


def resolve_citation(cited: str, seen: set[str]) -> str | None:
    """The returned doc id a citation names: itself, or the one id that ends with it
    when the model shortened it ("S005" for SYN-LA28-S005); None if none or several."""
    if cited in seen:
        return cited
    tail = "-" + cited.upper()
    matches = [s for s in seen if s.upper().endswith(tail)]
    return matches[0] if len(matches) == 1 else None


def needs_citation(final: dict, shown: set[str]) -> bool:
    """Whether an answer rests on nothing it can point to: no citation is a document it was shown."""
    if str(final.get("status", "")).lower() == "not_in_corpus":
        return False
    cited = [str(c).strip("[] ") for c in final.get("citations") or []]
    return not any(resolve_citation(c, shown) for c in cited)


def with_sources(answer, sources: str):
    """The answer text with the SOURCES lines after it: the answer is what is read, so
    why each disagreeing source differs belongs in it. A placeholder ("none", "n/a")
    adds nothing."""
    lines = [ln.strip().lstrip("-• ").strip() for ln in str(sources or "").splitlines()]
    lines = [ln for ln in lines if ln and not re.fullmatch(r"(none|n/?a|-+|\(.*leave.*\))\.?", ln, re.I)]
    if not lines or not isinstance(answer, str):
        return answer
    return answer.rstrip() + "\nOther sources: " + "; ".join(lines)


def call_key(call: dict) -> str:
    """A tool call's identity: its tool and arguments, empty values and key order aside."""
    args = {k: v for k, v in (call.get("args") or {}).items() if v not in (None, "", [], {})}
    return f"{call.get('tool')}:{json.dumps(args, sort_keys=True, default=str)}"


def _arguments(call: dict) -> dict:
    try:
        value = json.loads(call.get("arguments") or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


class Agent:
    def __init__(self, tg: TG, llm: LLM, tools: Tools, run_id: str):
        self.tg, self.llm, self.tools, self.run_id = tg, llm, tools, run_id
        if not tools.sports:
            tools.load_vocabulary()
        self.system = system_prompt(tools.vocabulary_text())

    def answer(self, qid: str, question: str, observer=None) -> dict[str, Any]:
        """Each model call is one self-contained turn: the system prompt, then the
        question with every result gathered so far. (gpt-oss on Groq calls
        functions reliably on a first turn and unreliably after `tool` messages,
        so the conversation is folded into one message rather than replayed.)"""
        started = time.perf_counter()
        trace = Trace(self.tg, qid, self.run_id)
        trace.observer = observer
        for attempt in range(ATTEMPTS):  # every attempt's steps and tokens stay in the trace
            final, rounds, shown = self._investigate(question, trace, attempt * MAX_REJECTED)
            if final is not None:
                break
        else:
            raise NoAnswer(f"no readable answer in {ATTEMPTS} attempts "
                           f"({trace.input_tokens} input and {trace.output_tokens} output tokens used)")

        if verify.needs_check(final, rounds):
            final = self._status_check(question, final, rounds, trace)
        record = self._finalise(qid, final, shown, trace)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000)
        # Every document the model was shown, in first-seen order: what retrieval
        # surfaced, so a missed document can be told from an unused one.
        record["evidence_doc_ids"] = shown
        record["trace"] = trace.steps
        return record

    def _investigate(self, question: str, trace: Trace, attempt: int) -> tuple[dict | None, list[str], list[str]]:
        """Plan, query and evaluate until the model answers: (its answer or None, each round's
        results, the documents it was shown)."""
        evidence: list[str] = []
        displayed: dict[str, None] = {}  # documents whose id was in a prompt: a cut result shows fewer than it found
        asked_for_citation = False
        first_step = len(trace.steps)
        rounds: list[str] = []
        seen: dict[str, int] = {}  # call_key -> the round that ran it
        final: dict | None = None
        notice = ""
        budget = EVIDENCE_CHARS  # `attempt` is the seed offset; it advances after a rejected generation

        for _ in range(MAX_LLM_CALLS + MAX_REJECTED):
            calls_made = sum(1 for s in trace.steps[first_step:]
                             if "input_tokens" in s and s.get("note") != REJECTED)
            if calls_made >= MAX_LLM_CALLS:
                break
            last = calls_made == MAX_LLM_CALLS - 1
            ts = now_iso()
            turn = self._turn(question, rounds, last, notice, budget)
            visible = set(_DOC_ID.findall(turn))
            displayed |= dict.fromkeys(d for d in evidence if d in visible)
            completion = self.llm.complete(
                [{"role": "system", "content": self.system}, {"role": "user", "content": turn}],
                tools=None if last else [QUERY_GRAPH], tool_choice="auto", seed_offset=attempt,
                rejections_ok=True)
            stage = "plan" if not rounds else "llm_review"
            calls = []
            if completion.tool_calls and completion.tool_calls[0]["name"] == "query_graph":
                calls = parse_calls(_arguments(completion.tool_calls[0]))[:MAX_CALLS_PER_ROUND]
            answer = None if calls else parse_final(completion.text)

            if answer is not None:
                if not rounds and not last:
                    # An answer before any lookup could only come from the
                    # model's own memory; it is refused.
                    trace.llm("plan", completion, ts, note="answered before querying; refused")
                    notice = "Your previous reply answered without querying the graph. Call query_graph first."
                    continue
                if not last and not asked_for_citation and needs_citation(answer, set(displayed)):
                    asked_for_citation = True
                    trace.llm("llm_answer", completion, ts, note="cites no document it was shown; asked again")
                    notice = ("Your previous reply cited no document from the results above. Reply again citing the "
                              "documents that support it, or call query_graph, or answer not_in_corpus.")
                    continue
                trace.llm("llm_answer", completion, ts)
                final = answer
                break
            if completion.finish_reason == TOO_LARGE:
                budget = int(budget * 0.6)
                trace.llm(stage, completion, ts, note=f"request too large; evidence cut to {budget} chars")
                continue
            if not calls:
                trace.llm(stage, completion, ts, note=REJECTED, raw=(completion.text or "")[:300])
                attempt += 1
                continue

            trace.llm(stage, completion, ts, requested=calls)
            notice = ""
            blocks = []
            for c in calls:
                # A call made earlier in this question returns what it returned then:
                # point at that result instead of querying again and repeating it
                # (one question re-ran the same empty searches three rounds running).
                key = call_key(c)
                if key in seen:
                    started_at, ts_r = time.perf_counter(), now_iso()
                    trace.local("repeat_call", started_at, ts_r, tool_called=c["tool"], same_as_round=seen[key])
                    blocks.append(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())}) -> "
                                  f"the same call as in round {seen[key]}; its result is above")
                    continue
                seen[key] = len(rounds) + 1
                out = self.tools.run(c["tool"], c["args"], trace)
                evidence += out.doc_ids
                text = out.text if len(out.text) <= MAX_RESULT_CHARS else (
                    out.text[:MAX_RESULT_CHARS] + "\n… (result truncated; narrow the call to see the rest)")
                shown = ", ".join(f"{k}={v}" for k, v in c["args"].items())
                blocks.append(f"{c['tool']}({shown}) -> {out.status}\n{text}")
            rounds.append("\n\n".join(blocks) or "no valid calls")
        return final, rounds, list(displayed)

    @staticmethod
    def _turn(question: str, rounds: list[str], last: bool, notice: str,
              budget: int = EVIDENCE_CHARS) -> str:
        parts = [f"Question: {question}"]
        # Rounds share the budget: a short round keeps all of its text and
        # leaves the rest to the others; a long one is cut from its end.
        kept = list(rounds)
        if sum(map(len, kept)) > budget:
            # Water-filling: the largest share every round can have so the total fits.
            lengths = sorted(len(b) for b in kept)
            left, share = budget, 0
            for i, n in enumerate(lengths):
                even = left // (len(lengths) - i)
                if n <= even:
                    left -= n
                    continue
                share = even
                break
            kept = [b if len(b) <= share or share == 0 and len(b) <= budget else
                    b[:share] + "\n… (cut to fit the request size)" for b in kept]
        for n, block in enumerate(kept, 1):
            parts.append(f"Results of round {n}:\n\n{block}")
        if notice:
            parts.append(notice)
        if last:
            parts.append(FORCE_FINAL)
        elif rounds:
            parts.append(RESULTS_TAIL)
        else:
            parts.append("Plan the calls needed and call query_graph.")
        return "\n\n".join(parts)

    def _status_check(self, question: str, final: dict, rounds: list[str], trace: Trace) -> dict:
        """One small model call on whether the answer gives what was asked, run on every
        answered or partial draft (agent/verify.py)."""
        facts = verify.open_facts(rounds)
        # The open facts trigger the check but are not shown to it: an unrelated
        # open fact of the same event made it doubt an established answer.
        prompt = verify.PROMPT.format(question=question, status=final.get("status"),
                                      answer=str(final.get("answer") or "")[:2500],
                                      explanation=str(final.get("explanation") or "")[:1000])
        ts = now_iso()
        try:
            # A provider that counts thinking against max_tokens (Gemini) left 1% of
            # verdicts empty at 600; only the tokens used are billed.
            c = self.llm.complete([{"role": "user", "content": prompt}], json_mode=True,
                                  max_tokens=verify.MAX_TOKENS, reasoning_effort="low")
        except Exception as exc:  # the check is a safeguard; the answer stands without it
            trace.local("status_check", time.perf_counter(), ts, note=f"skipped: {type(exc).__name__}")
            return final
        verdict = str(c.json().get("verdict", "")).lower()
        checked, note = verify.apply_verdict(final, verdict) if verdict in verify.VERDICTS else (final, "")
        trace.llm("status_check", c, ts, verdict=verdict or "unreadable", open_facts=len(facts),
                  **({"note": note} if note else {}))
        return checked

    def _finalise(self, qid: str, final: dict, evidence: list[str], trace: Trace) -> dict:
        """Deterministic, question-agnostic checks on the model's final answer."""
        started, ts = time.perf_counter(), now_iso()
        notes = []
        status = str(final.get("status", "")).strip().lower().replace(" ", "_")
        if status not in STATUSES:
            notes.append(f"status {status!r} normalised to 'answered'")
            status = "answered"
        seen = set(evidence)
        cited = [str(c).strip("[] ") for c in (final.get("citations") or []) if c]
        resolved = {c: resolve_citation(c, seen) for c in cited}
        kept = list(dict.fromkeys(r for r in resolved.values() if r))
        expanded = {c: r for c, r in resolved.items() if r and r != c}
        dropped = [c for c, r in resolved.items() if not r]
        if expanded:
            notes.append(f"shortened citations expanded to the returned ids: {expanded}")
        if dropped:
            notes.append(f"dropped citations no tool returned: {dropped}")
        if not kept and status != "not_in_corpus":
            # The documents the answer itself names count as its citations.
            text = f"{final.get('answer')} {final.get('explanation')}"
            kept = list(dict.fromkeys(d for d in _DOC_ID.findall(text) if d in seen))
            if kept:
                notes.append("cited the documents the answer names")
            else:
                notes.append("no document it was shown supports the answer; status set to not_in_corpus")
                status = "not_in_corpus"
        answer = final.get("answer")
        if str(answer).strip().strip(".").lower() == "not_in_corpus" and status != "not_in_corpus":
            notes.append(f"answer text is not_in_corpus; status {status!r} set to match")
            status = "not_in_corpus"
        if status == "not_in_corpus":
            answer = "not_in_corpus"
        elif answer in (None, ""):
            answer = ""
        else:
            answer = with_sources(answer, final.get("sources", ""))
        explanation = str(final.get("explanation") or "").strip()
        if not explanation:  # the format requires one; say plainly what the answer rests on
            explanation = (f"The answer rests on the cited records: {', '.join(kept)}." if kept and
                           status != "not_in_corpus" else "No tool result establishes what was asked.")
            notes.append("the model gave no explanation; a plain one was written from the citations")
        trace.local("answer_check", started, ts, citations_kept=len(kept), notes=notes)
        return {
            "qid": qid,
            "status": status,
            "answer": answer,
            "explanation": explanation,
            "citations": kept,
            "input_tokens": trace.input_tokens,
            "output_tokens": trace.output_tokens,
        }

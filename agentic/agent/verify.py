"""The status check: does the answer give what was asked, or only say it is not established?

The answer prompt defines the statuses, and the model still writes "answered"
over an answer whose content is "no official figure was recorded; unofficial
reports give 11 and 14 minutes". The corpus does not contain the value asked
for, so the brief's status is not_in_corpus, and an invented-looking answer
scores 0. The model gets this right when asked the one question on its own.

So, after the final answer and before the deterministic answer check:

    trigger   (code) the status is partial; or it is answered and a tool result of
              this question marked a fact NOT ESTABLISHED or UNCONFIRMED (the
              evidence layer found a fact the sources leave open)
    ask       (one small model call) what the draft does for the question:
                value   gives the specific thing asked for, established
                yes_no  answers a question of whether something is so, proves,
                        establishes or supersedes something
                part    gives some of the things asked for, not all
                none    the thing asked for is not established; the draft only
                        says so, or gives unofficial or unverified figures
    status    (code) none -> not_in_corpus, with the draft kept in the explanation
              (what the corpus does contain); part -> partial; otherwise unchanged

It is a trace step (`status_check`) with its tokens. Nothing here names a
question, an event or an answer.
"""
from __future__ import annotations

import re

OPEN_FACT = re.compile(r"NOT ESTABLISHED|UNCONFIRMED")
VERDICTS = ("value", "yes_no", "part", "none")
MAX_FACT_LINES = 12

PROMPT = """You check the status of a draft answer before it is returned. Judge only what the draft does for the question; do not judge the facts themselves.

Question: {question}

Draft answer (status {status}): {answer}

Facts that the corpus's sources leave NOT ESTABLISHED (no record establishes them) or UNCONFIRMED (only provisional or unofficial sources state them):
{facts}

What does the draft do for the question?
- "value": it gives the specific thing the question asks for (a name, number, time, place, list or reason), and the corpus establishes it
- "yes_no": the question asks whether something is so, or whether a source proves, establishes or supersedes something, and the draft answers that
- "part": the question asks for several things; the draft gives some that are established, and others are not established
- "none": the question asks for a specific thing that is not established; the draft can only say so, or give figures that are unofficial, estimated or unverified

Reply with JSON only: {{"verdict": "value" | "yes_no" | "part" | "none", "why": "<one sentence>"}}"""


def open_facts(results: list[str]) -> list[str]:
    """The lines of this question's tool results that mark a fact not established or unconfirmed."""
    lines = []
    for block in results:
        for line in block.splitlines():
            if OPEN_FACT.search(line) and line.strip() not in lines:
                lines.append(line.strip())
    return lines[:MAX_FACT_LINES]


def needs_check(final: dict | None, results: list[str]) -> bool:
    """A partial answer is always checked: when the one thing asked for is the part
    that is missing ("which two athletes did not start": the names are not
    recorded), it is not_in_corpus. An answered one is checked when the evidence
    left a fact open."""
    status = str((final or {}).get("status", "")).lower()
    return status == "partial" or (status == "answered" and bool(open_facts(results)))


def apply_verdict(final: dict, verdict: str) -> tuple[dict, str]:
    """The final answer with the status the verdict implies, and a note for the trace ('' if unchanged)."""
    status = str(final.get("status", "")).lower()
    if verdict == "none":
        draft = str(final.get("answer") or "").strip()
        explanation = str(final.get("explanation") or "").strip()
        kept = f"{explanation} What the corpus contains: {draft}".strip()
        return {**final, "status": "not_in_corpus", "explanation": kept}, f"status {status} -> not_in_corpus"
    if verdict == "part" and status == "answered":
        return {**final, "status": "partial"}, "status answered -> partial"
    return final, ""

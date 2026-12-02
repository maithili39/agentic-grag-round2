"""The status check: does the answer give what was asked, or only say it is not established?

The answer prompt defines the statuses, and the model still writes "answered"
over an answer whose content is "no official figure was recorded; unofficial
reports give 11 and 14 minutes". The corpus does not contain the value asked
for, so the brief's status is not_in_corpus, and an invented-looking answer
scores 0. The model gets this right when asked the one question on its own.

So, after the final answer and before the deterministic answer check:

    trigger   (code) the status is answered or partial. It first ran only beside a
              fact the evidence layer marked NOT ESTABLISHED or UNCONFIRMED, and
              that marker exists only for the LA 2028 records: a question about a
              figure an ordinary article simply lacks ("how many nations", a
              film's budget) was never checked. Replayed on the 116 answered
              drafts of the public, dev and calibration runs, it flips none of
              the correct ones (once "part" needs the draft's own word) and
              catches all four two-part drafts that name a missing figure. About
              550 tokens a question.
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
MAX_TOKENS = 2000

PROMPT = """You check the status of a draft answer before it is returned. Judge only what the draft itself (answer and explanation) says it can and cannot give for the question, and how it got it; take its facts as true.

Question: {question}

Draft answer (status {status}): {answer}

Its explanation: {explanation}

What does the draft do for the question?
- "value": it states the specific thing the question asks for (a name, number, time, place, list or reason) as established. When the question asks what sources, accounts or reports say, what they say is the thing asked for, verified or not: a draft that gives it (and says what is or is not confirmed) is "value", not "none"
- "yes_no": the question asks whether a source or record proves, establishes or supersedes something, and the draft gives a definite yes or no (for example "No: the blog does not supersede the jury's result")
- "part": the question asks for several things; the draft states some of them as established and itself says others are not recorded or not established. Do not judge from your own knowledge whether a list or answer is complete: a draft that names no missing part is "value"
- "none": the draft says the specific thing asked for is not recorded, not established or not verified (for example "no official duration was recorded", "the names are not given", "the corpus does not establish whether they are siblings"), possibly adding unofficial, estimated or unverified figures; or the draft gives only a figure it worked out itself (counted, added up or inferred from a list or table) because no document states it. A question whether something is so (not what a source shows), answered only with "the corpus does not establish it", is "none".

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
    """Every answered or partial draft is checked. A partial one whose missing part is
    the one thing asked for ("which two athletes did not start": the names are not
    recorded) is not_in_corpus; an answered one may say the asked figure is not
    recorded, or give only part of what was asked. `results` is kept for the
    trace's open-fact count."""
    status = str((final or {}).get("status", "")).lower()
    return status in ("answered", "partial")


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

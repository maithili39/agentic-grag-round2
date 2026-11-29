"""Grading one answer against a reference, fact by fact.

The organisers score "fact by fact with partial credit; lists must be complete,
and adding wrong items lowers the score". This grader follows that rule with the
LLM doing as little of the judging as possible:

    status      decided in code: a not_in_corpus reference scores 1 only when
                the system declined; a system that declines an answerable
                question scores 0.
    structured  references (names, numbers, lists, tables): the LLM only
                *extracts* what the answer states into the reference's JSON
                shape, without seeing the reference. Code then compares item by
                item and counts wrong extra items.
    facts       free-text references are split, once and by hand, into atomic
                facts (eval/*.jsonl). The LLM marks each fact stated, absent or
                contradicted by the answer text. Code then requires every
                number and time in a "stated" fact to appear in the answer, so
                a lenient verdict cannot pass an answer that omits "22:15".

    score = max(0, (structured units correct + facts stated - 0.5 x wrong extras)
                   / (structured units + facts))

Normalisation here is deliberately independent of agentic/text.py: a grader
that shares the system's normaliser would hide that normaliser's bugs.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

# ── normalisation ───────────────────────────────────────────────────────────
_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "đ": "d", "ł": "l", "þ": "th",
                          "œ": "oe", "ı": "i", "×": "x"})
_DASHES = re.compile(r"[‐-―−⁃﹘﹣－]")
_SPACES = re.compile(r"[      - ]")
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
                      "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100"})
_UNITS = [(re.compile(r"(\d)\s*(?:kilometres|kilometers|kilometre|kilometer|km)\b"), r"\1 km"),
          (re.compile(r"(\d)\s*(?:metres|meters|metre|meter|m)\b"), r"\1 metre"),
          (re.compile(r"(\d)\s*(?:kilograms|kilogram|kg)\b"), r"\1 kg")]


@lru_cache(maxsize=100_000)
def tokens(text: Any) -> tuple[str, ...]:
    """Comparison tokens: case, accents, dashes, possessives, units and number words unified."""
    if text is None:
        return ()
    s = str(text)
    s = _DASHES.sub("-", _SPACES.sub(" ", s)).lower().translate(_LETTERS)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)          # 10,000 -> 10000
    s = re.sub(r"['’]s\b", "", s).replace("'", "").replace("’", "")
    for pattern, repl in _UNITS:
        s = pattern.sub(repl, s)
    out = []
    for t in re.split(r"[^a-z0-9+.:]+", s):
        t = t.strip(".:")
        if t:
            out.append(_NUMBER_WORDS.get(t, t))
    return tuple(out)


def _contains(hay: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    for t in tokens(value):
        try:
            return float(t)
        except ValueError:
            continue
    return None


# ── nation codes ────────────────────────────────────────────────────────────
@dataclass
class Nations:
    """IOC code -> the names an answer may use for it ("JPN": Japan, Japanese)."""

    names: dict[str, set[tuple[str, ...]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Nations:
        table = json.loads(path.read_text(encoding="utf-8"))
        return cls({code: {tokens(n) for n in names} for code, names in table.items()
                    if not code.startswith("_")})

    def matches(self, code: str, text: Any) -> bool:
        t = tokens(text)
        if code.lower() in t:
            return True
        return any(_contains(t, name) for name in self.names.get(code, ()))


_NOC = re.compile(r"^[A-Z]{3}$")


def value_match(ref: Any, got: Any, nations: Nations) -> bool:
    """One reference value against one extracted value."""
    if got is None or got == "" or got == []:
        return False
    if isinstance(ref, bool):
        return str(got).strip().lower() in ("true", "yes") if ref else str(got).strip().lower() in ("false", "no")
    if isinstance(ref, (int, float)):
        g = _number(got)
        return g is not None and abs(g - float(ref)) < 1e-9
    if isinstance(ref, str) and _NOC.match(ref):
        return nations.matches(ref, got)
    rt, gt = tokens(ref), tokens(got)
    if not rt:
        return False
    if rt == gt or _contains(gt, rt):
        return True
    # The answer may drop one word of a long name ("100 metres" for "Men's 100
    # metres"), never a name down to one word ("Riner" is not "Teddy Riner").
    return len(gt) >= 2 and len(gt) >= len(rt) - 1 and _contains(rt, gt)


# ── structured comparison ───────────────────────────────────────────────────
@dataclass
class Tally:
    units: float = 0.0
    correct: float = 0.0
    extras: int = 0
    notes: list[str] = field(default_factory=list)

    def add(self, other: Tally) -> None:
        self.units += other.units
        self.correct += other.correct
        self.extras += other.extras
        self.notes += other.notes


def _field_credit(ref: Any, got: Any, nations: Nations) -> float:
    if isinstance(ref, list):
        got_list = got if isinstance(got, list) else ([got] if got is not None else [])
        if not ref:
            return 1.0 if not got_list else 0.0
        hit = sum(1 for r in ref if any(value_match(r, g, nations) for g in got_list))
        extra = sum(1 for g in got_list if not any(value_match(r, g, nations) for r in ref))
        return max(0.0, (hit - 0.5 * extra) / len(ref))
    return 1.0 if value_match(ref, got, nations) else 0.0


def _item_credit(ref: dict, got: Any, nations: Nations) -> float:
    if not isinstance(got, dict):
        return 0.0
    keys = [k for k in ref if ref[k] is not None]
    if not keys:
        return 1.0
    return sum(_field_credit(ref[k], got.get(k), nations) for k in keys) / len(keys)


def compare(ref: Any, got: Any, nations: Nations, path: str = "") -> Tally:
    """Units are the reference's facts: a scalar, a list item, a dict field."""
    t = Tally()
    if isinstance(ref, dict):
        # An extractor may wrap a single record in a list: same content, other shape.
        if isinstance(got, list) and len(got) == 1 and isinstance(got[0], dict):
            got = got[0]
        g = got if isinstance(got, dict) else {}
        for k, v in ref.items():
            if v is None:
                continue  # "not established" is graded as a fact, not a value
            t.add(compare(v, g.get(k), nations, f"{path}.{k}"))
        return t
    if isinstance(ref, list) and ref and all(isinstance(x, dict) for x in ref):
        got_items = [x for x in (got if isinstance(got, list) else []) if isinstance(x, dict)]
        pairs = sorted(((_item_credit(r, g, nations), i, j) for i, r in enumerate(ref)
                        for j, g in enumerate(got_items)), reverse=True)
        used_r, used_g = set(), set()
        for credit, i, j in pairs:
            if credit < 0.5 or i in used_r or j in used_g:
                continue
            used_r.add(i)
            used_g.add(j)
            t.correct += credit
            if credit < 1:
                t.notes.append(f"{path}[{i}] partly right ({credit:.2f})")
        t.units += len(ref)
        missing = [i for i in range(len(ref)) if i not in used_r]
        if missing:
            t.notes.append(f"{path}: {len(missing)} reference item(s) missing")
        # Only an item that asserts every value is a wrong extra: "2008 - not
        # recorded" lists a gap, it does not claim a wrong winner.
        extras = [g for j, g in enumerate(got_items) if j not in used_g
                  and all(v not in (None, "", []) for v in g.values())]
        t.extras += len(extras)
        if extras:
            t.notes.append(f"{path}: {len(extras)} extra item(s)")
        return t
    if isinstance(ref, list):
        got_list = got if isinstance(got, list) else ([got] if got not in (None, "") else [])
        free = list(got_list)
        for r in ref:
            hit = next((g for g in free if value_match(r, g, nations)), None)
            if hit is not None:
                free.remove(hit)
                t.correct += 1
            else:
                t.notes.append(f"{path}: missing {r!r}")
        t.units += len(ref)
        t.extras += len(free)
        if free:
            t.notes.append(f"{path}: extra {free!r}")
        return t
    t.units += 1
    if value_match(ref, got, nations):
        t.correct += 1
    else:
        t.notes.append(f"{path or 'answer'}: expected {ref!r}, got {got!r}")
    return t


def schema_of(ref: Any) -> Any:
    """The reference's shape with every value replaced by its type."""
    if isinstance(ref, dict):
        return {k: schema_of(v) for k, v in ref.items()}
    if isinstance(ref, list):
        if ref and all(isinstance(x, dict) for x in ref):
            keys: dict[str, Any] = {}
            for x in ref:
                for k, v in x.items():
                    keys.setdefault(k, schema_of(v))
            return [keys]
        return [schema_of(ref[0]) if ref else "<string>"]
    if isinstance(ref, bool):
        return "<true|false>"
    if isinstance(ref, (int, float)):
        return "<number>"
    if ref is None:
        return "<string or null>"
    return "<string>"


# ── LLM prompts ─────────────────────────────────────────────────────────────
PARSE_PROMPT = """Extract what an answer states into JSON. Do not judge whether it is correct.

Question: {question}
Answer: {answer}

Return {{"parsed": X}} where X has exactly this shape (field names are hints about meaning):
{schema}

Rules:
- Copy names, events and values as the answer writes them; numbers as digits.
- A list holds every item the answer lists, in its order, and nothing it does not list, even items that look wrong or irrelevant.
- Use null for a field the answer does not state. Fill a field the answer states once for all items (e.g. "won gold in: A, B, C") on every item it covers. When the question asks only for titles or wins, every listed item is a gold medal.
- Leave out items the answer says are missing, unknown or not recorded.
- A nation field: the IOC code if the answer gives one, otherwise the country name as written.
Reply with JSON only."""

FACTS_PROMPT = """Check which facts an answer states. Judge only the ANSWER text below; its wording may differ from the facts. Read the answer as a reply to the question: a bare name answering "who was in bronze position on the screen?" states that this person was in bronze position on the screen.

Question: {question}
Answer: {answer}

Facts:
{facts}

For each fact give one verdict:
- "stated": the answer says this (same meaning; paraphrase is fine; every name, number, date and time in the fact must be in the answer)
- "contradicted": the answer says something incompatible with it
- "absent": the answer does not say it
Reply with JSON only: {{"verdicts": [{{"n": 1, "verdict": "stated|contradicted|absent", "why": "a few words"}}]}}"""


def _numeric(text: str) -> set[str]:
    return {t for t in tokens(text) if re.search(r"\d", t)}


class GraderCache:
    """Grader replies keyed by the exact prompt, so re-grading the same answers is free and identical."""

    def __init__(self, path: Path | None):
        self.path = path
        self.rows: dict[str, dict] = {}
        if path and path.exists():
            for line in path.open(encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["key"]] = row
        self.tokens = 0

    def ask(self, llm, prompt: str) -> dict:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key in self.rows:
            return self.rows[key]["reply"]
        c = llm.complete([{"role": "user", "content": prompt}], json_mode=True, reasoning_effort="medium")
        reply = c.json()
        self.tokens += c.input_tokens + c.output_tokens
        row = {"key": key, "reply": reply}
        self.rows[key] = row
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return reply


# ── one question ────────────────────────────────────────────────────────────
def grade(ref: dict, ans: dict, llm, nations: Nations, cache: GraderCache) -> dict:
    """ref: {question, status, answer, facts?, struct?}; ans: one line of an answers file."""
    exp_status, status = ref["status"], ans.get("status")
    out: dict[str, Any] = {"qid": ans["qid"], "expected_status": exp_status, "status": status}
    if exp_status == "not_in_corpus":
        out.update(score=1.0 if status == "not_in_corpus" else 0.0,
                   reason="declined correctly" if status == "not_in_corpus" else "answered a question the corpus cannot answer")
        return out
    if status == "not_in_corpus":
        out.update(score=0.0, reason="declined an answerable question")
        return out

    answer = ans.get("answer")
    answer_text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    facts = ref.get("facts") or []
    # What is compared structurally: an explicit "struct" (None = facts only),
    # else nothing when the reference is free text split into facts, else the
    # reference answer itself.
    if "struct" in ref:
        struct = ref["struct"]
    elif facts:
        struct = None
    else:
        struct = ref.get("answer")
    tally = Tally()
    details: dict[str, Any] = {}

    if struct is not None:
        wrapped = struct if isinstance(struct, (dict, list)) else {"answer": struct}
        prompt = PARSE_PROMPT.format(question=ref["question"], answer=answer_text,
                                     schema=json.dumps(schema_of(wrapped), ensure_ascii=False))
        reply = cache.ask(llm, prompt)
        # The extractor sometimes returns the object itself instead of {"parsed": X}.
        parsed = reply["parsed"] if "parsed" in reply else (reply or None)
        details["parsed"] = parsed
        tally.add(compare(wrapped, parsed, nations))

    if facts:
        prompt = FACTS_PROMPT.format(question=ref["question"], answer=answer_text,
                                     facts="\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)))
        verdicts = {int(v.get("n", 0)): v for v in cache.ask(llm, prompt).get("verdicts", []) if isinstance(v, dict)}
        answer_numbers = _numeric(answer_text)
        judged = []
        for i, fact in enumerate(facts, 1):
            v = verdicts.get(i, {"verdict": "absent", "why": "no verdict"})
            verdict = str(v.get("verdict", "absent")).lower()
            missing = sorted(_numeric(fact) - answer_numbers)
            if verdict == "stated" and missing:
                verdict, v = "absent", {**v, "why": f"numbers not in the answer: {missing}"}
            judged.append({"fact": fact, "verdict": verdict, "why": v.get("why", "")})
            tally.units += 1
            if verdict == "stated":
                tally.correct += 1
            else:
                tally.notes.append(f"fact {verdict}: {fact}")
        details["facts"] = judged

    score = max(0.0, (tally.correct - 0.5 * tally.extras) / tally.units) if tally.units else 0.0
    out.update(score=round(score, 3), units=tally.units, correct=round(tally.correct, 3),
               wrong_extra=tally.extras, reason="; ".join(tally.notes) or "all facts stated", **details)
    return out

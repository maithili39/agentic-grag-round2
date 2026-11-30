"""Claims: the facts each source record and each event article asserts.

    python -m agentic.ingest.claims            # extract what is not cached yet (needs the LLM key)
    python -m agentic.ingest.claims --refresh  # extract every record again

Source records are short free text ("Two of the 42 registered entries did not
start"), so their claims are extracted once, at build time, by the LLM with a
fixed vocabulary of attributes. Every extracted claim must quote the record
word for word, and its number or time must appear in that quote; a claim that
fails is dropped and reported. Extractions are cached in claims_cache.jsonl
(committed), keyed by the record's text and the prompt version, so a rebuild
is deterministic and needs no LLM call.

Event articles add their infobox facts (venue, competitors, nations, medal
places) as claims of the highest tier in code: they are the final record.

Claims become Claim vertices; agentic/ingest/evidence.py resolves them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from agentic.config import CORPUS
from agentic.ingest.authority import EVENT_RECORD, LABEL, claim_tier, source_authority
from agentic.ingest.evidence import NOT_ESTABLISHED, PERSON_LEVEL, norm_value
from agentic.text import fold

CACHE = Path(__file__).with_name("claims_cache.jsonl")
PROMPT_VERSION = "claims-v2"
ATTRIBUTES = ("result_place", "medal_count", "venue", "scheduled_start", "actual_start", "competitors",
              "registered_entries", "nations", "badges", "incident_duration", "incident_occurred", "timing",
              "eligibility", "nationality", "result_credited_to", "relationship", "other")

PROMPT = """Extract the factual claims a source record makes, for a database that compares sources. Do not judge them; record what this record says.

Record {doc_id}
Publisher: {publisher}
Published: {published_local}
Title: {title}
Text: {body}

Events this record is linked to (give one of these ids on each claim):
{events}

Return {{"claims": [{{"event_id": "...", "attribute": "...", "subject": "...", "value": "...", "replaces": "...", "qualifier": "...", "effective_from": "...", "quote": "..."}}]}}

attribute, one of:
  result_place        an athlete's final place or medal (subject: athlete; value: the place as a number, gold=1, silver=2, bronze=3)
  medal_count         how many medals of one colour were awarded (subject: the colour; value: a number)
  venue               where the event is or was held (value: the venue)
  scheduled_start     when it was scheduled to start (value: ISO 8601 with UTC offset, e.g. 2028-07-15T18:30-07:00 for 18:30 PDT)
  actual_start        when it actually started (same format)
  competitors         how many athletes competed or started (value: a number)
  registered_entries  how many entries or slots were registered (value: a number)
  nations             how many nations or NOCs took part (value: a number)
  badges              how many accreditation badges were scanned (value: a number)
  incident_duration   how long an incident lasted (subject: the incident, e.g. "equipment pause"; value: minutes as a number)
  incident_occurred   whether an incident happened (subject: the incident; value: yes | no)
  timing              a recorded time (subject: the athlete and what is timed, e.g. "Caleb Tolliver 9,000 m split"; value: the time)
  eligibility         an athlete's permission to compete (subject: the athlete; value: cleared | barred | under review)
  nationality         an athlete's sporting nationality (subject: the athlete; value: IOC code)
  result_credited_to  the nation an athlete's result counts for (subject: the athlete; value: IOC code)
  relationship        a relationship between people (subject: the people; value: the relationship)
  other               any other fact (subject: what it is about)
Rules:
- One claim per fact the record states, including every athlete's place in a list of placings.
- A fact the record says is unknown, not recorded, missing or cannot be certified or confirmed: value "not established".
- A change (moved, rescheduled, replaced, corrected, interchanged): the claim is the NEW value, with the value it replaces in "replaces" (same format). Never make a separate claim of the old value from that sentence. Otherwise "replaces" is "".
- subject: names exactly as the record writes them; "" for a fact about the whole event.
- qualifier: official | provisional | projected | estimated | unverified | claimed | "" - only what the record itself says about the claim (a board marked provisional, "approx.", "projected", "could not be verified", a guess or speculation).
- effective_from: only when the record says when the fact takes effect (ISO 8601 with UTC offset); otherwise "".
- quote: the exact words of the record that state the claim, copied character for character.
Reply with JSON only."""


def record_hash(doc: dict) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{doc['text']}".encode()).hexdigest()[:16]


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    rows = [json.loads(line) for line in CACHE.open(encoding="utf-8") if line.strip()]
    return {r["key"]: r for r in rows}


def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", fold(s)).strip()


MAX_QUOTE_PIECES = 3   # a lead-in, the item quoted, and at most one more elided gap
MIN_PIECE_CHARS = 6    # a piece shorter than this could match almost anywhere
MAX_GAP_CHARS = 300    # pieces lie close together, as the parts of one list do


def quote_in_record(quote: str, record: str) -> bool:
    """Whether the quote is the record's own words: one exact passage, or up to
    MAX_QUOTE_PIECES exact passages in the record's order with short gaps, which
    is how one item of a list is quoted ("Displayed order: 3 Aurélien Bouchardy"
    from "Displayed order: 1 ..., 2 ..., 3 Aurélien Bouchardy"). Each piece is the
    longest prefix of the rest of the quote found after the previous piece."""
    q, r = _norm_space(quote), _norm_space(record)
    if not q:
        return False
    if q in r:
        return True
    pos, pieces = 0, 0
    while q:
        pieces += 1
        if pieces > MAX_QUOTE_PIECES:
            return False
        lo, hi, best, at = 1, len(q), 0, -1
        while lo <= hi:  # longest prefix of q found in r at or after pos (prefix matches are monotone)
            mid = (lo + hi) // 2
            i = r.find(q[:mid], pos)
            if i >= 0:
                best, at, lo = mid, i, mid + 1
            else:
                hi = mid - 1
        piece = q[:best].strip()
        if best == 0 or len(piece) < MIN_PIECE_CHARS or (pieces > 1 and at - pos > MAX_GAP_CHARS):
            return False
        pos, q = at + best, q[best:].lstrip()
    return True


def grounded(claim: dict, record_text: str) -> str:
    """'' if the claim is supported by the record's own words, else why not."""
    quote = str(claim.get("quote") or "")
    if not quote_in_record(quote, record_text):
        return "quote is not in the record"
    value = str(claim.get("value") or "")
    if norm_value(value) == NOT_ESTABLISHED:
        return ""
    attr = claim.get("attribute")
    q = _norm_space(quote)
    if attr in ("scheduled_start", "actual_start") or re.match(r"^\d{4}-\d{2}-\d{2}T", value):
        hm = re.search(r"T(\d{2}):(\d{2})", value)
        if hm and not re.search(rf"\b0?{int(hm.group(1))}:{hm.group(2)}\b", q):
            return f"time {hm.group(1)}:{hm.group(2)} is not in the quote"
        return ""
    if attr in ("competitors", "registered_entries", "nations", "badges", "medal_count", "incident_duration"):
        n = re.match(r"\d+", norm_value(value))
        words_ = ("zero one two three four five six seven eight nine ten eleven twelve").split()
        k = int(n.group(0)) if n else -1
        spelled = k < 13 and (re.search(rf"\b{words_[k]}\b", q) or (k == 2 and re.search(r"\bboth\b", q)))
        if n and not (re.search(rf"\b{n.group(0)}\b", q) or spelled):
            return f"number {n.group(0)} is not in the quote"
    if attr == "timing" and not re.search(re.escape(_norm_space(value)), q):
        return "time is not in the quote"
    return ""


def extract_record(llm, doc: dict, meta: dict, events: list[dict]) -> list[dict]:
    listing = "\n".join(f"  {e['id']} = {e['title']}" for e in events) or "  (none)"
    prompt = PROMPT.format(doc_id=doc["doc_id"], publisher=meta["publisher"], published_local=meta["published_local"],
                           title=doc["title"], body=meta["body"], events=listing)
    c = llm.complete([{"role": "user", "content": prompt}], json_mode=True, reasoning_effort="medium",
                     max_tokens=3000)
    return list(c.json().get("claims") or [])


def source_claims(doc: dict, meta: dict, events: list[dict], raw: list[dict]) -> tuple[list[dict], list[str]]:
    """Cached raw extractions -> checked claim rows, and the problems found."""
    auth = source_authority(meta["publisher"], doc["title"], meta["body"])
    event_ids = {e["id"] for e in events}
    text = f"{doc['title']}\n{meta['body']}"
    out, problems = [], []
    for i, c in enumerate(raw):
        attr = str(c.get("attribute") or "other")
        if attr not in ATTRIBUTES:
            attr = "other"
        eid = str(c.get("event_id") or "")
        if eid not in event_ids:
            if attr in PERSON_LEVEL and event_ids:
                # A fact about a person is not about one event: it is linked to
                # every event of the record (build_graph CLAIM_OF), so any of them
                # serves as its home.
                eid = sorted(event_ids)[0]
            elif len(event_ids) == 1:
                eid = next(iter(event_ids))
            else:
                problems.append(f"{doc['doc_id']} claim {i}: event {eid!r} is not one of its linked events")
                continue
        why = grounded({**c, "attribute": attr}, text)
        if why:
            problems.append(f"{doc['doc_id']} claim {i} ({attr} {c.get('value')!r}): {why}")
            continue
        qualifier = str(c.get("qualifier") or "").lower()
        # "could not be verified" said of a fact is the source's own finding,
        # not a doubt about its claim: a "not established" keeps the source's tier.
        ne = norm_value(c.get("value")) == NOT_ESTABLISHED
        tier = auth.tier if ne else claim_tier(auth.tier, qualifier)
        eff = str(c.get("effective_from") or "")
        out.append({
            "id": f"{doc['doc_id']}#c{i}", "event_id": eid, "attribute": attr,
            "subject": str(c.get("subject") or ""), "value": str(c.get("value") or ""),
            "value_norm": norm_value(c.get("value")), "replaces": str(c.get("replaces") or ""),
            "qualifier": qualifier,
            "effective_utc": norm_value(eff) if eff and norm_value(eff) != NOT_ESTABLISHED else "",
            "quote": str(c.get("quote") or ""), "source_id": doc["doc_id"], "source_kind": "record",
            "publisher": meta["publisher"], "published_local": meta["published_local"],
            "published_utc": meta["published_utc"], "tier": tier, "tier_label": LABEL[tier],
            "authority": auth.because + (f"; claim marked {qualifier}" if tier < auth.tier else ""),
        })
    return out, problems


_DATE_END = re.compile(r"(\d{1,2})(?:\s*[–-]\s*(\d{1,2}))?\s+([A-Z][a-z]+)\s+(\d{4})")
_MONTHS = {m: i for i, m in enumerate("January February March April May June July August September October "
                                      "November December".split(), 1)}


def event_end(date_raw: str) -> str:
    """'24–26 July 2028' -> '2028-07-26T23:59Z': when the article's result is in effect."""
    found = list(_DATE_END.finditer(date_raw or ""))
    if not found:
        return ""
    m = found[-1]
    day = int(m.group(2) or m.group(1))
    month = _MONTHS.get(m.group(3))
    return f"{m.group(4)}-{month:02d}-{day:02d}T23:59Z" if month else ""


def article_claims(event: dict) -> list[dict]:
    """The event article's own facts, as claims of the final record."""
    base = {"event_id": event["id"], "qualifier": "official", "effective_utc": event_end(event.get("date_raw", "")),
            "source_id": event["id"], "source_kind": "article", "publisher": "event article (final result)",
            "published_local": "", "published_utc": "", "tier": EVENT_RECORD, "tier_label": LABEL[EVENT_RECORD],
            "authority": "the event article's final result"}
    facts = []
    if event.get("venue"):
        facts.append(("venue", "", event["venue"], f"venue: {event['venue']}"))
    for attr in ("competitors", "nations"):
        if isinstance(event.get(attr), int) and event[attr] >= 0:
            facts.append((attr, "", str(event[attr]), f"{attr}: {event[attr]}"))
    for slot, place in (("gold", 1), ("gold2", 1), ("silver", 2), ("silver2", 2), ("bronze", 3), ("bronze2", 3)):
        if event.get(slot):
            facts.append(("result_place", event[slot], str(place), f"{slot}: {event[slot]}"))
    if event.get("bronze"):
        n = 2 if event.get("bronze2") else 1
        facts.append(("medal_count", "bronze", str(n), f"{n} bronze medallist(s) in the infobox"))
    return [{**base, "id": f"{event['id']}#a{i}", "attribute": a, "subject": s, "value": v,
             "value_norm": norm_value(v), "replaces": "", "quote": q} for i, (a, s, v, q) in enumerate(facts)]


def main() -> None:
    """Fill the cache: one LLM call per source record whose text or prompt changed."""
    from agentic.ingest.build_graph import (
        build_sources,  # the same records and links the graph uses
    )
    from agentic.llm import LLM

    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="?", type=Path, default=CORPUS)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cache = {} if args.refresh else load_cache()
    records = build_sources(args.corpus)
    current = {f"{r[0]['doc_id']}:{record_hash(r[0])}" for r in records}

    def save() -> None:  # only entries for the current records and prompt; rewritten after each record
        with CACHE.open("w", encoding="utf-8", newline="\n") as f:
            for row in sorted((r for k, r in cache.items() if k in current), key=lambda r: r["doc_id"]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    todo = [r for r in records if f"{r[0]['doc_id']}:{record_hash(r[0])}" not in cache]
    print(f"{len(records)} source records, {len(records) - len(todo)} cached, {len(todo)} to extract")
    if not todo:
        save()
        return
    llm = LLM()
    for doc, meta, events in todo:
        raw = extract_record(llm, doc, meta, events)
        key = f"{doc['doc_id']}:{record_hash(doc)}"
        cache[key] = {"key": key, "doc_id": doc["doc_id"], "prompt": PROMPT_VERSION, "claims": raw}
        _, problems = source_claims(doc, meta, events, raw)
        print(f"  {doc['doc_id']}: {len(raw)} claims" + (f", {len(problems)} dropped" if problems else ""))
        for p in problems:
            print(f"    dropped: {p}")
        save()


if __name__ == "__main__":
    sys.exit(main())

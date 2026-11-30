"""Resolving claims that disagree: which one the evidence supports, and why the others differ.

Claims (agentic/ingest/claims.py) are grouped by fact: the same event, the same
attribute and the same subject ("men's 100 metres / result_place / Aurélien
Bouchardy"). In each group:

    accepted    the claim of highest tier; among equals, the one effective last.
                If it says the fact is not established ("no official duration
                was recorded"), the fact is not established, whatever lower
                sources claim; if only provisional or unofficial sources state
                it, it is unconfirmed.
    confirms    another claim with the same value.
    rejected    a claim with another value, with every reason that applies:
                  lower authority     its tier is below the accepted claim's
                  superseded          same tier, effective earlier
                  published after     it appeared after the accepted claim took
                                      effect (later publication is not authority)
                  replaced            a record says it replaces this value
                                      ("moved from ...", "replaces draft v0.7")
                  repeats             an earlier record from another source
                                      carries the same value (a blog copying a
                                      provisional scoreboard, a directory
                                      reusing a draft)
                  other population    its number equals a different count in
                                      another record (42 registered entries, 38
                                      badges scanned)

`as_of` resolves the facts for a point in time: only claims published, and in
effect, by then. Nothing here knows an event or a question; the same rules run
at build time (the SUPERSEDES / REPEATS edges in TigerGraph) and in the
`evidence` tool.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timedelta

from agentic.ingest.authority import LABEL, OFFICIAL
from agentic.text import words

NOT_ESTABLISHED = "not established"
_NE_WORDS = re.compile(r"\b(not established|not recorded|no data|unknown|not certified|cannot be certified|"
                       r"could not be verified|not verified|unconfirmed|no official|none recorded)\b", re.I)
_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::\d{2})?\s*(Z|[+-−]\d{2}:?\d{2})?$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMBER = re.compile(r"^(?:approx\.?|about|around|c\.)?\s*(\d+(?:[.,:]\d+)*)\b")


def norm_value(value) -> str:
    """Comparable form: times to UTC, dates as dates, numbers bare, names as folded words."""
    s = str(value if value is not None else "").strip()
    if not s or _NE_WORDS.search(s):
        return NOT_ESTABLISHED
    if _ISO_DATE.match(s):  # a day with no time ("effective 1 February 2029"); not the number 2029
        return s
    m = _ISO.match(s)
    if m:
        y, mo, d, hh, mi, tz = m.groups()
        dt = datetime(int(y), int(mo), int(d), int(hh), int(mi))
        if tz and tz != "Z":
            sign = -1 if tz[0] in "-−" else 1
            digits = tz[1:].replace(":", "")
            dt = dt - sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:] or 0))
        return dt.strftime("%Y-%m-%dT%H:%MZ") if tz else dt.strftime("%Y-%m-%dT%H:%M")
    m = _NUMBER.match(s.lower())
    if m and len(s) < 24:
        return m.group(1).replace(",", "")
    return " ".join(words(s))


def subject_key(subject) -> str:
    return " ".join(words(subject or ""))


# One value per event: records name the subject differently ("equipment pause",
# "equipment hold-up", "the women's omnium"), so the subject is not part of the fact.
EVENT_LEVEL = {"venue", "scheduled_start", "actual_start", "competitors", "registered_entries", "nations",
               "incident_duration", "incident_occurred"}
# Facts about a person, not an event: the same across every event the record is about.
PERSON_LEVEL = {"nationality", "eligibility", "relationship"}


def fact_key(c: dict) -> tuple[str, str, str]:
    attr = c["attribute"]
    if attr in EVENT_LEVEL:
        return (c["event_id"], attr, "")
    if attr in PERSON_LEVEL:
        return ("", attr, subject_key(c.get("subject")))
    if attr == "other":  # free statements are not compared with one another
        return (c["event_id"], attr, f"{subject_key(c.get('subject'))} = {norm_value(c['value'])} @ {c['id']}")
    return (c["event_id"], attr, subject_key(c.get("subject")))


def when(c: dict) -> str:
    """When a claim takes effect: its stated effective time, else its publication."""
    return c.get("effective_utc") or c.get("published_utc") or ""


def resolve(claims: list[dict], as_of: str = "") -> list[dict]:
    """Group claims by fact and resolve each group. `as_of` is an ISO date or time (UTC)."""
    live, pending = [], []
    for c in claims:
        if as_of and c.get("published_utc") and c["published_utc"][:len(as_of)] > as_of:
            continue  # not yet published at that time
        if as_of and when(c) and when(c)[:len(as_of)] > as_of:
            pending.append(c)  # published, but takes effect later
            continue
        live.append(c)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in live:
        groups[fact_key(c)].append(c)
    # A record that says what it replaces ("moved from 29 July 19:00",
    # "replaces draft v0.7") rejects the claims carrying the replaced value.
    replaced: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for c in live:
        if c.get("replaces"):
            replaced[fact_key(c)].append((norm_value(c["replaces"]), c))

    out = []
    for key, group in sorted(groups.items()):
        ranked = sorted(group, key=lambda c: (c["tier"], when(c), c.get("published_utc") or ""), reverse=True)
        acc = ranked[0]
        acc_v = norm_value(acc["value"])
        others = []
        for c in ranked[1:]:
            v = norm_value(c["value"])
            if v == acc_v:
                others.append({"claim": c, "relation": "confirms", "reasons": []})
                continue
            reasons = []
            for old, by in replaced.get(key, []):
                if old == v and by is not c and (by.get("published_utc") or "") >= (c.get("published_utc") or ""):
                    reasons.append(f"replaced by {by['source_id']} ({LABEL[by['tier']]}, published "
                                   f"{by.get('published_local') or by.get('published_utc')})")
                    break
            if c["tier"] < acc["tier"]:
                reasons.append(f"lower authority: {LABEL[c['tier']]} (accepted: {LABEL[acc['tier']]})")
            elif when(c) < when(acc):
                reasons.append(f"superseded by {acc['source_id']} (effective {when(acc)})")
            if acc_v != NOT_ESTABLISHED and acc.get("published_utc") and c.get("published_utc") \
                    and c["published_utc"] > when(acc):
                reasons.append(f"published after {acc['source_id']} took effect ({when(acc)})")
            for e in sorted(group, key=lambda x: x.get("published_utc") or ""):
                if e is not c and e["source_id"] != c["source_id"] and norm_value(e["value"]) == v \
                        and (e.get("published_utc") or "") < (c.get("published_utc") or ""):
                    reasons.append(f"repeats the value of {e['source_id']} ({LABEL[e['tier']]}, published "
                                   f"{e.get('published_local') or e.get('published_utc')})")
                    break
            if re.fullmatch(r"\d+", v):
                for e in live:
                    if e["event_id"] == c["event_id"] and e["attribute"] != c["attribute"] \
                            and norm_value(e["value"]) == v:
                        reasons.append(f"other population: {v} is the {e['attribute'].replace('_', ' ')} "
                                       f"in {e['source_id']}")
                        break
            if acc_v == NOT_ESTABLISHED:
                reasons.append(f"not established by any record of higher authority ({acc['source_id']})")
            others.append({"claim": c, "relation": "rejected", "reasons": reasons})
        if acc_v == NOT_ESTABLISHED:
            status = "not established"
        elif acc["tier"] < OFFICIAL:  # only provisional or unofficial sources say so
            status = "unconfirmed"
        else:
            status = "established"
        out.append({"event_id": key[0], "attribute": key[1], "subject": acc.get("subject") or "",
                    "status": status, "accepted": acc, "others": others,
                    "pending": [c for c in pending if fact_key(c) == key]})
    return out


def relation_edges(resolved: list[dict]) -> list[tuple[str, str, str, str]]:
    """(edge type, from claim, to claim, reason) for the graph: SUPERSEDES from the
    accepted claim to each claim it rejects, REPEATS from a claim to the earlier
    claim whose value it carries, CONFIRMS between agreeing claims."""
    edges = []
    for r in resolved:
        acc = r["accepted"]
        for o in r["others"]:
            c = o["claim"]
            if o["relation"] == "confirms":
                edges.append(("CONFIRMS", c["id"], acc["id"], ""))
                continue
            edges.append(("SUPERSEDES", acc["id"], c["id"], "; ".join(o["reasons"])))
        claims = [r["accepted"]] + [o["claim"] for o in r["others"]]
        for c in claims:
            v = norm_value(c["value"])
            earlier = [e for e in claims if e is not c and e["source_id"] != c["source_id"]
                       and norm_value(e["value"]) == v
                       and (e.get("published_utc") or "") < (c.get("published_utc") or "")]
            if earlier and c is not acc and v != norm_value(acc["value"]):
                e = min(earlier, key=lambda x: x.get("published_utc") or "")
                edges.append(("REPEATS", c["id"], e["id"], "same value, published later"))
    return edges

"""How much a source can be trusted, from what kind of source it says it is.

Each LA 2028 source record states its publisher ("LA28 athletics photo-finish
jury (signed result)", "Cycling stats blog"). The tier comes from a fixed
vocabulary of source *types*, applied to the publisher, title and opening of the
body. It names no record, event or athlete: a new record of a known type gets
the right tier.

    5  decision        signed, certified or binding acts; juries; registers; notices
    5  event record    the event article's final result (assigned in claims.py)
    4  official record official timing data, registrations, schedules, logs, operations
    3  media           media feeds and other secondary official channels
    2  provisional     drafts, provisional displays, preliminary data, open reviews
    1  unofficial      blogs, fans, aggregators, newsletters, headlines, tourism
                       sites, witness notes, analytics, automated messages

A claim can carry its own qualifier ("approx.", "projected", "could not be
verified"); claims.py caps the claim's tier by it, whatever its source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DECISION, EVENT_RECORD, OFFICIAL, MEDIA, PROVISIONAL, UNOFFICIAL = 5, 5, 4, 3, 2, 1
LABEL = {5: "decision / final record", 4: "official record", 3: "media channel", 2: "provisional",
         1: "unofficial"}

# Order matters: the first family that matches decides.
_STRONG_UNOFFICIAL = r"\b(blog|fan|fans|spectator|aggregator|third[- ]party|tourism|social media|automated|ticketing)\b"
_DECISION = r"\b(signed|certified|certificate|binding|jury|decision|register|notice|verification)\b"
_WEAK_UNOFFICIAL = r"\b(bulletin|newsletter|headline|headlines|roundup|notebook|voice note|memo|analytics|stats)\b"
_PROVISIONAL = r"\b(provisional|preliminary|draft|subject to change|under review|query opened)\b"
_OFFICIAL = r"\b(official|timing|registration|database|schedule|log|operations|federation|inspector|desk|" \
            r"delegation|entry list|starters)\b"
_MEDIA = r"\b(feed|media)\b"


@dataclass(frozen=True)
class Authority:
    tier: int
    label: str
    because: str  # the words that decided it, for the trace and the answer


def source_authority(publisher: str, title: str = "", body: str = "") -> Authority:
    """Tier of a source record. The publisher is read first, so a signed jury
    result that mentions "the preliminary scoreboard" stays a decision; the
    title and body can only mark a record of no decisive publisher provisional
    (a "draft", a board headed "PROVISIONAL RESULTS", a query "under review")."""
    pub = (publisher or "").lower()
    head = f"{title} {body or ''}".lower()
    for pattern, tier in ((_STRONG_UNOFFICIAL, UNOFFICIAL), (_DECISION, DECISION),
                          (_WEAK_UNOFFICIAL, UNOFFICIAL)):
        m = re.search(pattern, pub)
        if m:
            return Authority(tier, LABEL[tier], f"publisher: {m.group(0)}")
    m = re.search(_PROVISIONAL, pub) or re.search(_PROVISIONAL, head)
    if m:
        return Authority(PROVISIONAL, LABEL[PROVISIONAL], f"marked {m.group(0)}")
    m = re.search(_OFFICIAL, pub)
    if m:
        return Authority(OFFICIAL, LABEL[OFFICIAL], f"publisher: {m.group(0)}")
    m = re.search(_MEDIA, pub)
    if m:
        return Authority(MEDIA, LABEL[MEDIA], f"publisher: {m.group(0)}")
    return Authority(MEDIA, LABEL[MEDIA], "publisher of no known type")


# Claim qualifiers and the highest tier a claim carrying them can have.
QUALIFIER_CAP = {"official": 5, "": 5, "none": 5, "provisional": PROVISIONAL, "preliminary": PROVISIONAL,
                 "projected": UNOFFICIAL, "estimated": UNOFFICIAL, "approximate": UNOFFICIAL,
                 "unverified": UNOFFICIAL, "claimed": UNOFFICIAL, "speculation": UNOFFICIAL}


def claim_tier(source_tier: int, qualifier: str) -> int:
    return min(source_tier, QUALIFIER_CAP.get((qualifier or "").lower(), source_tier))

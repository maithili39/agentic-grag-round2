"""Text normalisation shared by ingestion, the GSQL parameters and the tools.

Everything that compares a question's wording with a stored value goes through
these functions, on both sides. If the loader folded "Bjørndalen" one way and the
tool folded the question another way, a lookup would miss for a reason nobody
could see in the trace, so there is exactly one definition of each.

Two forms are used:

* `fold(text)`: lower case, accents removed, dashes and apostrophes unified.
  Used for substring search over prose (`Chunk.text_fold`).
* `word_key(text)`: the folded words joined by single spaces and padded with a
  space at each end (" men 100 metre "). Stored on Event, EventSeries, Athlete,
  Person, Film and OfficeTerm vertices so a GSQL `LIKE "% word %"` test is a
  whole-word match: "men" must not match inside "women".
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Letters NFKD does not decompose. "Bjørndalen" must fold to "bjorndalen" so a
# question typed without the slashed o still reaches the athlete.
_SPECIAL = str.maketrans({
    "ø": "o", "Ø": "o", "æ": "ae", "Æ": "ae", "ß": "ss", "đ": "d", "Đ": "d",
    "ł": "l", "Ł": "l", "þ": "th", "Þ": "th", "œ": "oe", "Œ": "oe", "ı": "i",
    "–": "-", "—": "-", "−": "-", "‐": "-", "’": "'", "‘": "'", "`": "'",
    "×": "x",
})


@lru_cache(maxsize=200_000)
def fold(text: str | None) -> str:
    """Case- and accent-insensitive form of a string, whitespace collapsed."""
    if not text:
        return ""
    s = str(text).translate(_SPECIAL)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.lower()).strip()


# Unit spellings that differ between articles of the same event across years
# ("100 metres", "100-metre", "100 m"). Only applied directly after a number, so
# the word "m" elsewhere is left alone.
_UNIT_AFTER_NUMBER = [
    (re.compile(r"(\d)\s*-?\s*(?:kilometres|kilometers|kilometre|kilometer|km)\b"), r"\1 kilometre"),
    (re.compile(r"(\d)\s*-?\s*(?:metres|meters|metre|meter|m)\b"), r"\1 metre"),
    (re.compile(r"(\d)\s*-?\s*(?:kg)\b"), r"\1 kg"),
]
_POSSESSIVE = re.compile(r"'s\b")
_NON_WORD = re.compile(r"[^a-z0-9+.]+")
# Thousands separators ("10,000 metres") and decimals ("63.5 kg") survive as
# one token; a full stop that is not between digits does not.
_THOUSANDS = re.compile(r"(\d),(\d{3})\b")
_STRAY_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")


@lru_cache(maxsize=200_000)
def words(text: str | None) -> tuple[str, ...]:
    """The comparison words of a name: "Men's 10,000 metres" -> (men, 10000, metre).

    The possessive is dropped so "men's" and "mens" both give "men", and the
    unit after a number is unified so "50-metre freestyle" and "50 metres
    freestyle" are the same event.
    """
    s = fold(text)
    s = _THOUSANDS.sub(r"\1\2", s)
    s = _POSSESSIVE.sub("", s)
    for pattern, repl in _UNIT_AFTER_NUMBER:
        s = pattern.sub(repl, s)
    s = _NON_WORD.sub(" ", s)
    s = _STRAY_DOT.sub(" ", s)
    return tuple(w for w in s.split() if w)


def word_key(text: str | None) -> str:
    """Padded word string for whole-word `LIKE` tests in GSQL."""
    w = words(text)
    return f" {' '.join(w)} " if w else ""


def slug(text: str | None) -> str:
    """Stable vertex id from a display name."""
    return "-".join(words(text)) or "unknown"


# Words a question uses around an event name that are never part of the name
# itself. Dropped from event-name queries so that "the men's 80 kg taekwondo
# event at the Olympics" can still be matched word for word against "men 80 kg".
FILLER = frozenset({
    "the", "a", "an", "at", "in", "of", "event", "events", "olympic", "olympics",
    "games", "summer", "winter", "competition", "final", "race", "contest",
})


def query_words(text: str | None, drop: frozenset[str] | set[str] = FILLER) -> list[str]:
    """Words of a lookup query, with filler and duplicates removed, order kept."""
    out: list[str] = []
    for w in words(text):
        if w in drop or w in out:
            continue
        if re.fullmatch(r"(18|19|20)\d\d", w):
            continue  # a year belongs in the year filter, not the name
        out.append(w)
    return out

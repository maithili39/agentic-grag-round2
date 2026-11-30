"""Deterministic parsing of corpus documents. No LLM is involved in ingestion.

The corpus renders each Wikipedia infobox as a `[Infobox kind]` line followed by
indented `key: value` lines. A document can carry several (a film plus its
soundtrack album, a tennis event plus its Olympic event box), so every block is
parsed and callers pick the one they need.

Nothing is imputed. A field the source omits stays absent, so a count of
"events with a nations figure" is the real one and an answer can say a figure
is missing rather than inventing it.
"""
from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta, timezone

from agentic.text import words

_BLOCK_RE = re.compile(r"^\[Infobox ([^\]]+)\]\s*$")
_FIELD_RE = re.compile(r"^\s+([A-Za-z_][A-Za-z0-9_/]*):\s*(.*)$")

OLYMPIC = "Olympic event"


def infobox_blocks(text: str) -> list[tuple[str, dict[str, str]]]:
    """Every infobox in the document, in order: [(kind, {field: value})]."""
    blocks: list[tuple[str, dict[str, str]]] = []
    current: dict[str, str] | None = None
    for line in text.split("\n"):
        m = _BLOCK_RE.match(line)
        if m:
            current = {}
            blocks.append((m.group(1).strip(), current))
            continue
        if current is None:
            continue
        if not line.strip():
            current = None  # a blank line ends the block; prose follows
            continue
        f = _FIELD_RE.match(line)
        if f and f.group(2).strip():
            current.setdefault(f.group(1), f.group(2).strip())
    return blocks


def first_block(text: str, kind: str | None = None) -> dict[str, str]:
    for k, fields in infobox_blocks(text):
        if kind is None or k == kind:
            return fields
    return {}


def infobox_kind(text: str) -> str:
    blocks = infobox_blocks(text)
    return blocks[0][0] if blocks else ""


def body_text(text: str) -> str:
    """The prose after the infobox blocks (and after a synthetic-data notice)."""
    lines = text.split("\n")
    out, in_box = [], False
    for line in lines:
        if _BLOCK_RE.match(line):
            in_box = True
            continue
        if in_box:
            if not line.strip():
                in_box = False
            continue
        out.append(line)
    return "\n".join(out).strip()


# ── Olympic events ──────────────────────────────────────────────────────────
_TITLE_RE = re.compile(
    r"^(?P<sport>.+?)\s+at\s+the\s+(?P<year>\d{4})\s+(?P<season>Summer|Winter)"
    r"\s+(?:Youth\s+)?Olympics\s*[–—-]\s*(?P<event>.+)$"
)


def parse_event_title(title: str) -> dict | None:
    """"Judo at the 2012 Summer Olympics – Men's +100 kg" -> sport, year, season, event."""
    m = _TITLE_RE.match(title)
    if not m:
        return None
    return {"sport": m.group("sport").strip(), "year": int(m.group("year")),
            "season": m.group("season"), "event": m.group("event").strip()}


GENDERS = ("men", "women", "mixed")
GENDER_LABEL = {"men": "Men's", "women": "Women's", "mixed": "Mixed"}
_NAME_REACH = 4  # words that may stand between a gender word and the event's name ("men's 20 kilometre individual")


def _in_order(sub: tuple[str, ...], seq: tuple[str, ...]) -> bool:
    it = iter(seq)
    return all(w in it for w in sub)


def first_sentence(prose: str) -> str:
    """The article's opening sentence: "The men's light flyweight event was part of ..."."""
    text = " ".join(prose.split())
    return re.split(r"(?<=[a-z0-9)][.!?])\s+(?=[A-Z0-9])", text, maxsplit=1)[0] if text else ""


def stated_gender(name: str, *texts: str | None) -> str:
    """The gender an event's own article states for it: "men", "women", "mixed" or "".

    Older articles title an event without the gender ("Light flyweight") that
    later ones carry once a women's event of the same name exists ("Men's light
    flyweight"); their infobox or opening sentence usually still says it ("The
    men's light flyweight event was part of the boxing programme"). Read in order:
    the title's event name, then each text given (infobox `event`, opening
    sentence). In a text, a gender word counts only when it names this event,
    i.e. the event's name words follow it, in order, within a few words: "The
    Mixed 470 was" counts, "open to both men and women" does not. Nothing is
    guessed: an article that states no gender gives "".
    """
    name_w = words(name)
    if name_w and name_w[0] in GENDERS:
        return name_w[0]
    for text in texts:
        w = words(text)
        for i, x in enumerate(w):
            if x in GENDERS and name_w and _in_order(name_w, w[i + 1:i + 1 + len(name_w) + _NAME_REACH]):
                return x
    return ""


_COUNT_RE = re.compile(r"^\s*(\d[\d,]*)\s*(.*)$")


def parse_count(raw: str | None) -> tuple[int | None, str]:
    """'87' -> (87, '');  '23 teams' -> (23, 'teams');  missing -> (None, '')."""
    if not raw:
        return None, ""
    m = _COUNT_RE.match(raw)
    if not m:
        return None, ""
    unit = m.group(2).strip().lower()
    unit = re.split(r"[\s(]", unit)[0] if unit else ""
    return int(m.group(1).replace(",", "")), unit


# Medal cells concatenate team members without a separator ("Rudolf DombiRoland
# Kökény"): a lower-case letter directly followed by an upper-case one is the
# join point, unless the capital belongs to a surname prefix ("McDonald").
_JOIN_RE = re.compile(r"(?<=[a-zßäöüéèáíóúñçøåæ])(?=[A-ZÁÀÂÄÃÅÇÉÈÊËÍÌÎÏÑÓÒÔÖÕÚÙÛÜÝŽŠČĆĐØÆŁŚŻ])")
_PREFIXES = ("mac", "mc", "o'", "d'", "fitz", "de", "van", "von", "le", "la", "du",
             "da", "di", "del", "der", "st", "ter")


def split_names(raw: str | None) -> list[str]:
    """A medal cell -> the individual names in it."""
    if not raw:
        return []
    parts: list[str] = []
    for chunk in re.split(r"\s*,\s*|\s+and\s+|\s*;\s*", raw.strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        pieces, last = [], 0
        for m in _JOIN_RE.finditer(chunk):
            i = m.start()
            if any(chunk[last:i].lower().endswith(p) for p in _PREFIXES):
                continue
            pieces.append(chunk[last:i])
            last = i
        pieces.append(chunk[last:])
        parts.extend(p.strip() for p in pieces if p.strip())
    return parts


# (cell field, NOC field spellings, medal colour). Both `bronzeNOC2` and
# `bronze2NOC` occur: the Paris 2024 articles use one, the LA 2028 ones the other.
MEDAL_FIELDS = (
    ("gold", ("goldNOC",), "gold"),
    ("gold2", ("goldNOC2", "gold2NOC"), "gold"),
    ("silver", ("silverNOC",), "silver"),
    ("silver2", ("silverNOC2", "silver2NOC"), "silver"),
    ("bronze", ("bronzeNOC",), "bronze"),
    ("bronze2", ("bronzeNOC2", "bronze2NOC"), "bronze"),
)


def medal_cells(fields: dict[str, str]) -> list[tuple[str, str, str]]:
    """[(medal colour, raw cell, NOC)] for every medal cell present."""
    out = []
    for cell, noc_fields, colour in MEDAL_FIELDS:
        raw = fields.get(cell)
        if not raw:
            continue
        noc = next((fields[f] for f in noc_fields if fields.get(f)), "")
        out.append((colour, raw, noc.strip().upper()))
    return out


def parse_results_table(text: str) -> list[dict]:
    """Rows of a "Results table" whose header names Athlete and Nation columns.

    The LA 2028 articles carry one ("Rank | Athlete | Nation | Time"). It records
    who competed and who was disqualified, which the infobox alone does not.
    """
    if "Results table" not in text:
        return []
    lines = text.split("Results table", 1)[1].strip().split("\n")
    if not lines:
        return []
    header = [h.strip().lower() for h in lines[0].split("|")]
    if "athlete" not in header or "nation" not in header:
        return []
    i_rank = header.index("rank") if "rank" in header else 0
    i_ath, i_noc = header.index("athlete"), header.index("nation")
    i_mark = len(header) - 1 if len(header) > 3 else None
    rows = []
    for line in lines[1:]:
        cells = [c.strip() for c in line.split("|")]
        if len(cells) != len(header) or not cells[i_ath]:
            break
        # Only well-formed rows: a place or a status code, and a three-letter NOC.
        # A misaligned table elsewhere in the corpus puts record notes in these columns.
        if not (re.fullmatch(r"=?\d{1,3}|DSQ|DQ|DNF|DNS|NM|AC|—|-", cells[i_rank])
                and re.fullmatch(r"[A-Za-z]{3}", cells[i_noc])):
            continue
        rows.append({"rank": cells[i_rank], "athlete": cells[i_ath], "noc": cells[i_noc].upper(),
                     "mark": cells[i_mark] if i_mark is not None else ""})
    return rows


# ── Dates ───────────────────────────────────────────────────────────────────
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_MONTH_RE = "(" + "|".join(_MONTHS) + ")"


def parse_date(raw: str | None) -> tuple[date | None, str]:
    """A display date -> (date, precision). Precision is 'day', 'month' or 'year'.

    Handles "January 5, 1995", "19 April 1978", "January 1983", "1949-08-24",
    "1999 09 08" and a bare year. Anything else is (None, '') rather than a guess.
    """
    if not raw:
        return None, ""
    s = raw.strip().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    m = re.search(r"\b(\d{4})[-\s](\d{1,2})[-\s](\d{1,2})\b", s)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])), "day"
        except ValueError:
            return None, ""
    m = re.search(_MONTH_RE + r"\s+(\d{1,2}),?\s+(\d{4})", s)
    if m:
        return _safe(int(m[3]), _MONTHS[m[1]], int(m[2])), "day"
    m = re.search(r"(\d{1,2})\s+" + _MONTH_RE + r",?\s+(\d{4})", s)
    if m:
        return _safe(int(m[3]), _MONTHS[m[2]], int(m[1])), "day"
    m = re.search(_MONTH_RE + r",?\s+(\d{4})", s)
    if m:
        return _safe(int(m[2]), _MONTHS[m[1]], 1), "month"
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", s)
    if m:
        return date(int(m[1]), 1, 1), "year"
    return None, ""


def _safe(y: int, mo: int, d: int) -> date | None:
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def describe_duration(start: date, end: date) -> tuple[int, str]:
    """(days, "7 years, 11 months and 28 days") for a term in office."""
    days = (end - start).days
    y, mo, d = end.year - start.year, end.month - start.month, end.day - start.day
    if d < 0:
        mo -= 1
        prev_month_end = date(end.year, end.month, 1) - timedelta(days=1)
        d += prev_month_end.day
    if mo < 0:
        y -= 1
        mo += 12
    parts = [f"{n} {unit}{'s' if n != 1 else ''}"
             for n, unit in ((y, "year"), (mo, "month"), (d, "day")) if n]
    text = (", ".join(parts[:-1]) + " and " + parts[-1]) if len(parts) > 1 else (parts[0] if parts else "0 days")
    return days, text


# ── Money (film budgets and box office) ─────────────────────────────────────
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "crore": 1e7, "lakh": 1e5}
_MONEY_RE = re.compile(
    r"(?P<cur>US\$|\$|£|€|₹|¥|rs\.?\s*)?\s*(?P<lo>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*[–\-—]\s*\$?(?P<hi>\d[\d,]*(?:\.\d+)?))?\s*(?P<scale>thousand|million|billion|crore|lakh)?",
    re.IGNORECASE,
)


def parse_money(raw: str | None) -> dict | None:
    """'$65–70 million' -> {low: 65e6, high: 70e6, currency: 'USD'}; None if unreadable.

    Only the first amount in the cell is read; the cell often goes on to give a
    second figure for another market. The currency is reported, not converted:
    a ratio of rupees to dollars is meaningless, so the tools refuse to compute one.
    """
    if not raw:
        return None
    m = _MONEY_RE.search(raw)
    if not m:
        return None
    scale = _SCALE.get((m.group("scale") or "").lower(), 1.0)
    lo = float(m.group("lo").replace(",", "")) * scale
    hi = float(m.group("hi").replace(",", "")) * scale if m.group("hi") else lo
    cur = (m.group("cur") or "").strip().lower()
    if cur in ("$", "us$"):
        currency = "USD"
    elif cur == "£":
        currency = "GBP"
    elif cur == "€":
        currency = "EUR"
    elif cur in ("₹", "rs", "rs.") or (m.group("scale") or "").lower() in ("crore", "lakh"):
        currency = "INR"
    elif cur == "¥":
        currency = "JPY"
    else:
        currency = ""
    if lo <= 0:
        return None
    return {"low": lo, "high": hi, "currency": currency}


# ── LA 2028 source records ──────────────────────────────────────────────────
_SOURCE_RE = re.compile(r"^Source:\s*(.+)$", re.M)
_PUBLISHED_RE = re.compile(
    r"^Published:\s*(\d{4})-(\d{2})-(\d{2})\s+(\d{1,2}):(\d{2})\s*([A-Z]{2,5})?\s*"
    r"(?:\(UTC\s*([+\-−])\s*(\d{1,2}):(\d{2})\))?", re.M)

# Words in a publisher description that mark a signed or binding act. This is a
# hint about form only; the agent still has to weigh content and timing, because
# a signed record can itself be superseded by a later one.
_SIGNED_RE = re.compile(r"\b(signed|certified|certificate|binding)\b", re.I)


def parse_source_record(text: str) -> dict | None:
    """The header of a source record: publisher, publication time, body."""
    src = _SOURCE_RE.search(text)
    pub = _PUBLISHED_RE.search(text)
    if not src or not pub:
        return None
    y, mo, d, hh, mm, tz = int(pub[1]), int(pub[2]), int(pub[3]), int(pub[4]), int(pub[5]), pub[6] or ""
    offset = timedelta(0)
    if pub[7]:
        sign = -1 if pub[7] in "-−" else 1
        offset = sign * timedelta(hours=int(pub[8]), minutes=int(pub[9]))
    local = datetime(y, mo, d, hh, mm, tzinfo=timezone(offset))
    body = text[pub.end():].strip()
    publisher = src.group(1).strip()
    return {
        "publisher": publisher,
        "published_local": f"{y:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d} {tz}".strip(),
        "published_utc": local.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "pub_year": y,
        "signed": bool(_SIGNED_RE.search(publisher)),
        "body": body,
    }

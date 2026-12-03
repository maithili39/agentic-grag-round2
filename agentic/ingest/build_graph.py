"""corpus.jsonl -> typed property graph, written as data/graph/{vertices,edges}.jsonl.

Deterministic and LLM-free: every vertex and edge comes from a rule over the
document's own structure (infobox fields, titles, result tables, source-record
headers), so rebuilding from the same corpus gives the same graph byte for byte.

    python -m agentic.ingest.build_graph path/to/corpus.jsonl

What becomes what (see docs/ARCHITECTURE.md for the full schema):

* Olympic event articles -> Event, linked to Games, Sport, Venue, EventSeries
  (the same event across editions), Athlete (MEDAL and PLACED edges) and
  Nation (WON_BY_NATION edges).
* Film articles -> Film, linked to Person by DIRECTED and STARRED.
* Officeholder articles -> one OfficeTerm per office block, linked to its
  holder and to the predecessor and successor Person vertices.
* LA 2028 source records -> Source, linked to the Event it is ABOUT and the
  Athletes it MENTIONS.
* Every document -> Doc, whose text is chunked separately for the vector index.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from agentic.config import GRAPH_DIR
from agentic.ingest.parse import (
    GENDER_LABEL,
    GENDERS,
    OLYMPIC,
    body_text,
    describe_duration,
    first_block,
    first_sentence,
    infobox_blocks,
    infobox_kind,
    medal_cells,
    parse_count,
    parse_date,
    parse_event_title,
    parse_money,
    parse_results_table,
    parse_source_record,
    split_names,
    stated_gender,
)
from agentic.text import fold, slug, word_key, words

PERSON_KINDS = {"officeholder", "person", "writer", "scientist"}


def person_words(title_name: str, infobox_name: str | None) -> str:
    """Whole-word key for a person under both names their article uses.

    Articles are keyed by title (with a middle initial, which is how other
    articles link to the person) but the infobox may use another form (without
    it); a lookup
    by either must reach the same vertex.
    """
    combined = list(words(title_name))
    for w in words(clean_name(infobox_name or "")):
        if w not in combined:
            combined.append(w)
    return f" {' '.join(combined)} " if combined else ""


def clean_name(raw: str) -> str:
    """A display name without list bullets or a disambiguating parenthesis."""
    name = re.sub(r"\s*\(.*\)\s*$", "", raw or "")
    return re.sub(r"^[^\w]+", "", name).strip()


class Graph:
    """Accumulates vertices (merged by type and id) and edges (deduplicated)."""

    def __init__(self) -> None:
        self.vertices: dict[tuple[str, str], dict] = {}
        self.edges: dict[tuple, dict] = {}
        self.sources: list[tuple[dict, dict]] = []  # (source record doc, parsed header)

    def vertex(self, vtype: str, vid: str, **attrs) -> str:
        key = (vtype, vid)
        if key not in self.vertices:
            self.vertices[key] = {"type": vtype, "id": vid}
        row = self.vertices[key]
        for k, v in attrs.items():
            if v is not None and v != "" and (k not in row or row[k] in (None, "")):
                row[k] = v
        return vid

    def edge(self, etype: str, src_type: str, src: str, dst_type: str, dst: str, **attrs) -> None:
        key = (etype, src_type, src, dst_type, dst, tuple(sorted(attrs.items())))
        self.edges.setdefault(key, {"type": etype, "from_type": src_type, "from": src,
                                    "to_type": dst_type, "to": dst, **attrs})


def doc_kind(doc: dict) -> str:
    text = doc["text"]
    if doc["doc_id"].startswith("SYN-LA28-S") or parse_source_record(text) and not infobox_blocks(text):
        return "source_record"
    if f"[Infobox {OLYMPIC}]" in text and parse_event_title(doc["title"]):
        return "olympic_event"
    kind = infobox_kind(text)
    if kind == "film":
        return "film"
    if kind in PERSON_KINDS:
        return "officeholder" if kind == "officeholder" else "person"
    return "other"


def infobox_text(text: str, limit: int = 2500) -> str:
    """The raw infobox lines, for showing a non-event document's facts to the agent."""
    out = []
    for line in text.split("\n"):
        if line.startswith("[Infobox") or line.startswith("  "):
            out.append(line)
        elif out and not line.strip():
            if sum(len(x) for x in out) > limit:
                break
            continue
        elif out:
            break
    return "\n".join(out)[:limit]


# ── Olympic events ──────────────────────────────────────────────────────────
def event_genders(docs: list[dict]) -> dict[str, str]:
    """The gender each event article's title omits, where the articles settle it.

    Older titles omit a gender that later ones carry once a women's event of the
    same name exists: "Light flyweight" (1988-2004), "Men's light flyweight"
    (2012-2016). Without it the two are filed as different events, and a trend
    or repeat-winner answer covers half the editions. The articles that share an
    ungendered title (same sport, season and name) are one group; the gender is
    what their own infobox or opening sentence states (parse.stated_gender):

    * all that state one agree: it is the group's gender, including members
      that state none (the same title at another Games is the same event);
    * they disagree ("Finn" was an open event in some Games and a men's one in
      others): the articles describe different events, the group is left as is;
    * none states one: nothing is guessed.

    Returns doc_id -> "men" | "women" | "mixed" for the settled groups only.
    """
    groups: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    for doc in docs:
        t = parse_event_title(doc["title"]) if doc_kind(doc) == "olympic_event" else None
        if not t or words(t["event"])[:1] in {(x,) for x in GENDERS}:
            continue
        fields = first_block(doc["text"], OLYMPIC)
        stated = stated_gender(t["event"], fields.get("event"), first_sentence(body_text(doc["text"])))
        groups[(fold(t["sport"]), t["season"].lower(), words(t["event"]))].append((doc["doc_id"], stated))
    settled: dict[str, str] = {}
    for members in groups.values():
        said = {gender for _, gender in members if gender}
        if len(said) == 1:
            gender = said.pop()
            settled.update((doc_id, gender) for doc_id, _ in members)
    return settled


def add_event(g: Graph, doc: dict, athletes_by_games: dict, gender: str = "") -> None:
    t = parse_event_title(doc["title"])
    fields = first_block(doc["text"], OLYMPIC)
    sport, year, season, name = t["sport"], t["year"], t["season"], t["event"]
    games_id = f"{year}-{season}"
    competitors, unit = parse_count(fields.get("competitors"))
    teams, _ = parse_count(fields.get("teams"))
    nations, _ = parse_count(fields.get("nations"))
    cells = medal_cells(fields)
    gold_names = split_names(next((raw for c, raw, _ in cells if c == "gold"), ""))
    team = bool(teams) or unit == "teams" or len(gold_names) > 1
    # event_name stays as titled; the series key and the search words carry the
    # gender the title omits when the articles settle it (event_genders).
    named = f"{GENDER_LABEL[gender]} {name[:1].lower()}{name[1:]}" if gender else name
    series_id = f"{fold(sport)}|{season.lower()}|{' '.join(words(named))}"
    eid = doc["doc_id"]

    attrs = {
        "title": doc["title"], "sport": sport, "event_name": name, "words": word_key(named),
        "games_id": games_id, "year": year, "season": season,
        "venue": fields.get("venue") or fields.get("venues"),
        "date_raw": fields.get("date") or fields.get("dates"),
        "competitors": competitors if unit not in ("teams",) else None,
        "teams": teams if teams else (competitors if unit == "teams" else None),
        "nations": nations, "win_value": fields.get("win_value"),
        "synthetic": bool(doc.get("synthetic")), "team_event": team, "series_id": series_id,
    }
    seen: Counter = Counter()
    for colour, raw, noc in cells:
        # A second cell of one colour (a shared bronze, a tie) goes to `bronze2`.
        slot = colour if not seen[colour] else f"{colour}2"
        seen[colour] += 1
        attrs[slot] = raw
        attrs[slot + "_noc"] = noc
    g.vertex("Event", eid, **attrs)
    g.edge("DESCRIBES", "Doc", eid, "Event", eid)

    g.vertex("Games", games_id, year=year, season=season, name=f"{year} {season} Olympics")
    g.edge("AT_GAMES", "Event", eid, "Games", games_id)
    g.vertex("Sport", slug(sport), name=sport, words=word_key(sport))
    g.edge("IN_SPORT", "Event", eid, "Sport", slug(sport))
    g.vertex("EventSeries", series_id, sport=sport, season=season, name=named,
             words=word_key(named))
    g.edge("IN_SERIES", "Event", eid, "EventSeries", series_id)
    venue = attrs["venue"]
    if venue:
        g.vertex("Venue", slug(venue), name=venue)
        g.edge("HELD_AT", "Event", eid, "Venue", slug(venue))

    for colour, raw, noc in cells:
        names = split_names(raw)
        for person in names:
            aid = slug(person)
            g.vertex("Athlete", aid, name=person, words=word_key(person))
            g.edge("MEDAL", "Event", eid, "Athlete", aid, medal=colour, noc=noc,
                   team_size=len(names))
            athletes_by_games[games_id][aid] = person
        if noc:
            g.vertex("Nation", noc)
            g.edge("WON_BY_NATION", "Event", eid, "Nation", noc, medal=colour)

    for row in parse_results_table(doc["text"]):
        aid = slug(row["athlete"])
        g.vertex("Athlete", aid, name=row["athlete"], words=word_key(row["athlete"]))
        g.edge("PLACED", "Event", eid, "Athlete", aid, place=row["rank"], noc=row["noc"],
               mark=row["mark"])
        athletes_by_games[games_id][aid] = row["athlete"]


def chain_games(g: Graph) -> None:
    """NEXT_EDITION between consecutive Games of one season, from the corpus's own Games."""
    by_season: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (vtype, vid), v in g.vertices.items():
        if vtype == "Games":
            by_season[v["season"]].append((v["year"], vid))
    for editions in by_season.values():
        editions.sort()
        for (y0, a), (y1, b) in zip(editions, editions[1:], strict=False):
            g.edge("NEXT_EDITION", "Games", a, "Games", b, gap_years=y1 - y0)


# ── Films ───────────────────────────────────────────────────────────────────
def add_film(g: Graph, doc: dict) -> None:
    fields = first_block(doc["text"], "film")
    title = fields.get("name") or re.sub(r"\s*\(.*?film\)\s*$", "", doc["title"])
    released = fields.get("released", "")
    when, _ = parse_date(released)
    budget, gross = parse_money(fields.get("budget")), parse_money(fields.get("gross"))
    attrs = {"title": title, "words": word_key(title), "released": released,
             "year": when.year if when else None,
             "budget": fields.get("budget"), "gross": fields.get("gross"),
             "runtime": fields.get("runtime"), "country": fields.get("country")}
    if budget:
        attrs.update(budget_low=budget["low"], budget_high=budget["high"],
                     budget_currency=budget["currency"])
    if gross:
        attrs.update(gross_low=gross["low"], gross_high=gross["high"],
                     gross_currency=gross["currency"])
    g.vertex("Film", doc["doc_id"], **attrs)
    g.edge("DESCRIBES", "Doc", doc["doc_id"], "Film", doc["doc_id"])
    for field_name, etype in (("director", "DIRECTED_BY"), ("starring", "STARRING")):
        for person in split_names(fields.get(field_name)):
            pid = slug(person)
            g.vertex("Person", pid, name=person, words=word_key(person))
            g.edge(etype, "Film", doc["doc_id"], "Person", pid)


# ── Officeholders ───────────────────────────────────────────────────────────
_ORDINAL = re.compile(r"\b\d+(st|nd|rd|th)\b|\band\b")


def office_title(block: dict[str, str]) -> str:
    """The office a numbered infobox block describes, when it says."""
    for key in ("office", "order", "title"):
        if block.get(key):
            return block[key]
    if block.get("jr/sr"):
        return f"{block['jr/sr']} from {block['state']}" if block.get("state") else block["jr/sr"]
    if block.get("constituency_MP"):
        return f"Member of Parliament for {block['constituency_MP']}"
    if block.get("state_house"):
        return f"Member of the {block['state_house']} House of Representatives"
    if block.get("state_senate"):
        return f"Member of the {block['state_senate']} Senate"
    return ""


def office_key(title: str) -> str:
    """An office title without its ordinals, folded: "2nd and 4th Mayor of X" -> "mayor of x"."""
    return " ".join(_ORDINAL.sub(" ", fold(title)).split())


def add_officeholder(g: Graph, doc: dict) -> None:
    fields = first_block(doc["text"], "officeholder")
    holder = clean_name(doc["title"])
    pid = slug(holder)
    g.vertex("Person", pid, name=holder, words=person_words(holder, fields.get("name")),
             doc_id=doc["doc_id"])
    g.edge("DESCRIBES", "Doc", doc["doc_id"], "Person", pid)

    blocks: dict[str, dict[str, str]] = defaultdict(dict)
    order: list[str] = []
    for key, value in fields.items():
        m = re.match(r"^(.*?)(\d*)$", key)
        base, suffix = m.group(1), m.group(2)
        if suffix not in blocks:
            order.append(suffix)
        blocks[suffix][base] = value
    order.sort(key=lambda s: int(s) if s else 0)

    # An unnumbered-office block continues the office named most recently above
    # it -- including by a block that carries no dates of its own -- which is how
    # the infobox shows a second, non-consecutive term. Such terms are marked
    # office_stated=False so the agent can say the office is inferred.
    previous = ""
    seq = 0
    for suffix in order:
        block = blocks[suffix]
        explicit = office_title(block)
        if explicit:
            previous = explicit
        if not any(k in block for k in ("term_start", "term_end", "predecessor", "successor")):
            continue
        title = explicit or previous
        seq += 1
        start, _ = parse_date(block.get("term_start"))
        end, _ = parse_date(block.get("term_end"))
        days, duration = describe_duration(start, end) if start and end else (None, "")
        tid = f"{doc['doc_id']}#{suffix or '0'}"
        g.vertex("OfficeTerm", tid, holder=holder, office=title, office_key=office_key(title),
                 office_stated=bool(explicit), seq=seq,
                 term_start=block.get("term_start"), term_end=block.get("term_end"),
                 start_iso=start.isoformat() if start else None,
                 end_iso=end.isoformat() if end else None,
                 days=days, duration=duration,
                 predecessor=block.get("predecessor"), successor=block.get("successor"),
                 doc_id=doc["doc_id"])
        g.edge("HELD_TERM", "Person", pid, "OfficeTerm", tid)
        for field_name, etype in (("predecessor", "TERM_PREDECESSOR"), ("successor", "TERM_SUCCESSOR")):
            other = block.get(field_name)
            if other and fold(other) not in ("position established", "position abolished", "office established"):
                oid = slug(other)
                g.vertex("Person", oid, name=other, words=word_key(other))
                g.edge(etype, "OfficeTerm", tid, "Person", oid)


def add_person_doc(g: Graph, doc: dict) -> None:
    fields = infobox_blocks(doc["text"])[0][1]
    name = clean_name(doc["title"])
    g.vertex("Person", slug(name), name=name, words=person_words(name, fields.get("name")),
             doc_id=doc["doc_id"])
    g.edge("DESCRIBES", "Doc", doc["doc_id"], "Person", slug(name))


# ── LA 2028 source records ──────────────────────────────────────────────────
def _contains(seq: tuple[str, ...], sub: tuple[str, ...]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def link_sources(g: Graph, sources: list[tuple[dict, dict]], athletes_by_games: dict) -> Counter:
    """Source -ABOUT-> Event and Source -MENTIONS-> Athlete, by what the record names.

    Candidate events are those of a Games held in the publication year or the year
    before. A record is ABOUT an event when it names the event (as a whole-word
    sequence: "men's sabre" never matches inside "women's sabre"); a name shared
    by several events is narrowed by the sport or venue the record also names.
    A record that names no event but names a medallist is ABOUT that medallist's
    events. Each edge records which rule made it.
    """
    events = [v for (t, _), v in g.vertices.items() if t == "Event"]
    stats: Counter = Counter()
    for doc, meta in sources:
        text_words = words(f"{doc['title']} {meta['publisher']} {meta['body']}")
        present = set(text_words)
        years = {meta["pub_year"], meta["pub_year"] - 1}
        pool = [e for e in events if e["year"] in years]

        # All candidate events whose name the record contains.
        by_name = [e for e in pool if _contains(text_words, words(e["event_name"]))]

        def distinctive_sport_word(e: dict, by_name=by_name, present=present) -> bool:
            # A word of this event's sport that no other sport sharing the
            # event's name has: "table" picks table tennis among the sports
            # with a "men's singles" (badminton, tennis, table tennis).
            rivals = {x["sport"] for x in by_name if x["event_name"] == e["event_name"]} - {e["sport"]}
            rival_words = {w for s in rivals for w in words(s)}
            return any(w in present and w not in rival_words for w in words(e["sport"]))

        named = []
        for e in by_name:
            name_w = words(e["event_name"])
            # A name made only of generic words ("Women's individual", "Men's
            # singles") is shared across sports; it identifies an event only
            # when the record also names that event's sport or venue, or a word
            # of its sport that no rival sport has.
            generic = set(name_w) <= {"men", "women", "mixed", "open", "individual", "team",
                                      "singles", "doubles"}
            if generic and not (_contains(text_words, words(e["sport"])) or
                                (e.get("venue") and _contains(text_words, words(e["venue"]))) or
                                distinctive_sport_word(e)):
                continue
            named.append(e)
        if len(named) > 1:
            by_sport = [e for e in named if _contains(text_words, words(e["sport"]))]
            by_venue = [e for e in named if e.get("venue") and _contains(text_words, words(e["venue"]))]
            named = by_sport or by_venue or named
            if len(named) > 1:
                # Events sharing a venue and a name: a distinctive sport word decides.
                named = [e for e in named if distinctive_sport_word(e)] or named
            if len(named) > 1:
                # Prefer the most specific name: a full event name over a
                # shorter name that is a prefix of it.
                longest = max(len(words(e["event_name"])) for e in named)
                named = [e for e in named if len(words(e["event_name"])) == longest]

        mentioned = set()
        for gid in {e["games_id"] for e in pool}:
            for aid, name in athletes_by_games.get(gid, {}).items():
                w = words(name)
                if len(w) >= 2 and _contains(text_words, w):
                    mentioned.add(aid)
        for aid in sorted(mentioned):
            g.edge("MENTIONS", "SourceRecord", doc["doc_id"], "Athlete", aid)

        about = {e["id"]: "event_name" for e in named}
        if not about and mentioned:
            for (etype, _st, src, _dt, dst, _), _row in list(g.edges.items()):
                if etype == "MEDAL" and dst in mentioned and src in {e["id"] for e in pool}:
                    about.setdefault(src, "medallist")
        if not about:
            # A record that names a sport and a medallist's surname, even in the
            # plural or possessive ("Two Tursunovs on the archery podiums"), is
            # about that medallist's events in that sport.
            stems = {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in present}
            for e in pool:
                if not _contains(text_words, words(e["sport"])):
                    continue
                for colour in ("gold", "silver", "bronze", "gold2", "silver2", "bronze2"):
                    surname = words(e.get(colour) or "")[-1:]
                    if surname and len(surname[0]) > 3 and (surname[0] in present or surname[0] in stems):
                        about.setdefault(e["id"], "sport_and_surname")
        for eid, via in sorted(about.items()):
            g.edge("ABOUT", "SourceRecord", doc["doc_id"], "Event", eid, via=via)
            stats[via] += 1
        if not about:
            stats["unlinked"] += 1
    return stats


_MONTHS = ("January February March April May June July August September October November "
           "December").split()


def written_date(iso_local: str) -> str:
    """ "2028-07-28 09:00 PDT" -> "28 July 2028", the way questions name a date."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", iso_local or "")
    return f"{int(m.group(3))} {_MONTHS[int(m.group(2)) - 1]} {m.group(1)}" if m else ""


def add_source(g: Graph, doc: dict, meta: dict) -> None:
    g.vertex("SourceRecord", doc["doc_id"], title=doc["title"], publisher=meta["publisher"],
             published_local=meta["published_local"], published_utc=meta["published_utc"],
             is_signed=meta["signed"], body=meta["body"],
             text_fold=fold(f"{doc['title']} {meta['publisher']} {meta['body']} "
                            f"published {written_date(meta['published_local'])}"))
    g.edge("DESCRIBES", "Doc", doc["doc_id"], "SourceRecord", doc["doc_id"])


# ── claims ──────────────────────────────────────────────────────────────────
def linked_events(g: Graph, source_id: str) -> list[dict]:
    ids = sorted(dst for (t, _s, src, _d, dst, _), _row in g.edges.items() if t == "ABOUT" and src == source_id)
    return [g.vertices[("Event", i)] for i in ids]


def add_claims(g: Graph, sources: list[tuple[dict, dict]]) -> Counter:
    """Claim vertices from every source record (cached LLM extraction) and from the
    articles of the events those records are about, resolved by evidence.py into
    SUPERSEDES / REPEATS / CONFIRMS edges."""
    from agentic.ingest.claims import article_claims, load_cache, record_hash, source_claims
    from agentic.ingest.evidence import PERSON_LEVEL, relation_edges, resolve

    cache = load_cache()
    claims, missing, problems = [], [], []
    events_with_sources: dict[str, dict] = {}
    source_events: dict[str, list[str]] = {}
    for doc, meta in sources:
        events = linked_events(g, doc["doc_id"])
        source_events[doc["doc_id"]] = [e["id"] for e in events]
        for e in events:
            events_with_sources[e["id"]] = e
        row = cache.get(f"{doc['doc_id']}:{record_hash(doc)}")
        if row is None:
            missing.append(doc["doc_id"])
            continue
        rows, bad = source_claims(doc, meta, events, row["claims"])
        claims += rows
        problems += bad
    if missing:
        raise SystemExit(f"{len(missing)} source record(s) have no extracted claims ({', '.join(missing[:5])}...): "
                         f"run `python -m agentic.ingest.claims` (needs the LLM key)")
    for e in events_with_sources.values():
        claims += article_claims(e)

    status = {}
    for r in resolve(claims):
        status[r["accepted"]["id"]] = ("not established" if r["status"] == "not established" else "accepted", "")
        for o in r["others"]:
            status[o["claim"]["id"]] = (o["relation"], "; ".join(o["reasons"]))
    for c in claims:
        st, why = status.get(c["id"], ("accepted", ""))
        g.vertex("Claim", c["id"], **{k: c[k] for k in (
            "event_id", "attribute", "subject", "value", "value_norm", "replaces", "qualifier", "effective_utc",
            "quote", "source_id", "source_kind", "publisher", "published_local", "published_utc", "tier",
            "tier_label", "authority")}, status=st, reasons=why)
        src_type = "SourceRecord" if c["source_kind"] == "record" else "Event"
        g.edge("ASSERTS", src_type, c["source_id"], "Claim", c["id"])
        # A fact about a person belongs to every event its record is about.
        targets = source_events.get(c["source_id"], []) if c["attribute"] in PERSON_LEVEL else []
        for eid in sorted(set(targets) | {c["event_id"]}):
            g.edge("CLAIM_OF", "Claim", c["id"], "Event", eid)
    for etype, a, b, reason in relation_edges(resolve(claims)):
        g.edge(etype, "Claim", a, "Claim", b, reason=reason)
    for p in problems:
        print(f"  claim dropped: {p}")
    return Counter(c["source_kind"] for c in claims) + Counter({"dropped": len(problems)})


# ── driver ──────────────────────────────────────────────────────────────────
def build_sources(corpus: Path) -> list[tuple[dict, dict, list[dict]]]:
    """Each source record with its parsed header and the events it is linked to."""
    g = build(corpus, with_claims=False)
    return [(doc, meta, linked_events(g, doc["doc_id"])) for doc, meta in g.sources]


def build(corpus: Path, with_claims: bool = True) -> Graph:
    g = Graph()
    athletes_by_games: dict[str, dict[str, str]] = defaultdict(dict)
    sources: list[tuple[dict, dict]] = []
    kinds: Counter = Counter()
    with corpus.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    genders = event_genders(docs)
    for doc in docs:
        kind = doc_kind(doc)
        kinds[kind] += 1
        g.vertex("Doc", doc["doc_id"], title=doc["title"], kind=kind,
                 synthetic=bool(doc.get("synthetic")),
                 approx_tokens=doc.get("approx_tokens") or 0,
                 infobox=infobox_text(doc["text"]) if kind != "source_record" else "")
        if kind == "olympic_event":
            add_event(g, doc, athletes_by_games, genders.get(doc["doc_id"], ""))
        elif kind == "film":
            add_film(g, doc)
        elif kind == "officeholder":
            add_officeholder(g, doc)
        elif kind == "person":
            add_person_doc(g, doc)
        elif kind == "source_record":
            meta = parse_source_record(doc["text"])
            if meta:
                add_source(g, doc, meta)
                sources.append((doc, meta))
    chain_games(g)
    stats = link_sources(g, sources, athletes_by_games)
    _attach_person_docs(g)
    g.sources = sources

    print(f"documents: {len(docs)}  " + "  ".join(f"{k}={v}" for k, v in kinds.most_common()))
    print(f"source links: {dict(stats)}")
    if with_claims:
        print(f"claims: {dict(add_claims(g, sources))}")
    return g


def _attach_person_docs(g: Graph) -> None:
    """A predecessor named in one article may have an article of their own."""
    by_title: dict[str, str] = {}
    for (vtype, vid), v in g.vertices.items():
        if vtype == "Doc" and v.get("kind") in ("officeholder", "person"):
            by_title[slug(re.sub(r"\s*\(.*\)\s*$", "", v["title"]))] = vid
    for (vtype, vid), v in g.vertices.items():
        if vtype == "Person" and not v.get("doc_id") and vid in by_title:
            v["doc_id"] = by_title[vid]


def write(g: Graph, out_dir: Path = GRAPH_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "vertices.jsonl").open("w", encoding="utf-8") as f:
        for v in g.vertices.values():
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    with (out_dir / "edges.jsonl").open("w", encoding="utf-8") as f:
        for e in g.edges.values():
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    vc = Counter(v["type"] for v in g.vertices.values())
    ec = Counter(e["type"] for e in g.edges.values())
    print("vertices: " + "  ".join(f"{k}={v}" for k, v in sorted(vc.items())))
    print("edges:    " + "  ".join(f"{k}={v}" for k, v in sorted(ec.items())))


def main() -> None:
    corpus = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if corpus is None:
        from agentic.config import CORPUS
        corpus = CORPUS
    write(build(corpus))


if __name__ == "__main__":
    main()

"""The agent's tools. Each is a general primitive over one or more installed queries.

A tool normalises its arguments (folded words, a canonical sport name), runs its
TigerGraph queries as trace steps, and renders the rows compactly with every
document id in [brackets] so the model can cite exactly what it saw. Counting,
grouping, sorting and extremes are done by the queries (or, for ordering rows a
query already computed, deterministically here), never by the model.

No tool knows what a question is about. The model picks tools and arguments; the
same calls serve questions nobody has written yet.
"""
from __future__ import annotations

import inspect
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from agentic.agent.trace import Trace
from agentic.config import AgentBudget
from agentic.text import FILLER, fold, query_words, words
from agentic.tg.client import TG, TigerGraphUnavailable, now_iso


@dataclass
class ToolOutput:
    text: str
    doc_ids: list[str] = field(default_factory=list)
    status: str = "ok"  # ok | empty | error


class ToolError(ValueError):
    """A bad argument, reported back to the model so it can correct the call."""


# ── result parsing ──────────────────────────────────────────────────────────
def _rows(result: list, key: str) -> list[dict]:
    for block in result:
        if isinstance(block, dict) and key in block:
            out = []
            for item in block[key] or []:
                if isinstance(item, dict) and "attributes" in item:
                    row = {"id": item.get("v_id")}
                    for k, v in item["attributes"].items():
                        k = k.split(".", 1)[1] if "." in k else k
                        row[k.lstrip("@")] = v
                    out.append(row)
                else:
                    out.append(item)
            return out
    return []


def _val(result: list, key: str, default=None):
    for block in result:
        if isinstance(block, dict) and key in block:
            return block[key]
    return default


def _present(v) -> bool:
    return v not in (None, "", -1, -1.0)


def _int(v) -> int | None:
    if v in (None, ""):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ToolError(f"expected a number, got {v!r}") from None


def _short_title(title: str) -> str:
    return re.sub(r" at the (\d{4}) (Summer|Winter) Olympics", r" \1", title or "")


def _medals(e: dict) -> str:
    parts = []
    for colour in ("gold", "silver", "bronze"):
        cells = []
        for slot in (colour, colour + "2"):
            if _present(e.get(slot)):
                noc = e.get(slot + "_noc")
                cells.append(f"{e[slot]} ({noc})" if _present(noc) else e[slot])
        if cells:
            parts.append(f"{colour} " + ", ".join(cells))
    return " · ".join(parts) if parts else "no medallists stated"


RESULT_CHARS = AgentBudget.from_env().result_chars  # what one result may hold before it is cut
MAX_SHORT_GROUPS = 100  # medal-table groups after the first 25, listed as name and count
INLINE_SOURCES = 6  # a single event's or athlete's records are short: show them whole


def _linked_sources(rows, lead: str = "source records", inline: bool = False) -> tuple[str, list[str]]:
    """Source records linked in the graph ("id | published | publisher | signed |
    title | body"), oldest first. Returns the text and the ids whose text it shows.

    For a list of events only the records' names are given, with how to read
    them; for one event or athlete (inline) up to INLINE_SOURCES records are
    shown in full, so the evidence that may contradict the article is in front
    of the model in the same step. A record is returned as evidence (citable)
    only when its text was shown.
    """
    parsed = []
    for r in rows or []:
        parts = [p.strip() for p in str(r).split(" | ")]
        if len(parts) >= 6:  # an athlete's rows carry the athlete's name first
            parsed.append(parts[-6:])
    if not parsed:
        return "", []
    parsed.sort(key=lambda p: p[1])
    if inline and len(parsed) <= INLINE_SOURCES:
        lines = [f"{lead} ({len(parsed)}, oldest first; they may disagree with each other or with the article):"]
        for rid, published, publisher, signed, title, body in parsed:
            lines.append(f"  [{rid}] published {published} | publisher: {publisher} | "
                         f"signed/certified/binding: {'yes' if signed == 'signed' else 'no'}\n"
                         f"    title: {title}\n    text: {body}")
        return "\n".join(lines), [p[0] for p in parsed]
    names = "; ".join(f"{p[0]} ({p[1]}, {p[2]})" for p in parsed)
    return (f"{lead} ({len(parsed)}): {names}. They may disagree with each other or with the article; "
            f"read them with source_records"), []


_MONTH = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}


def parse_date(text) -> str:
    """A date as the model or a question writes it -> "YYYY-MM-DD", or "-MM-DD"
    when no year is given (matched inside the stored local timestamp)."""
    s = str(text or "").strip().lower()
    if not s:
        return ""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return m.group(0)
    year = re.search(r"\b(19|20)\d\d\b", s)
    day = re.search(r"\b([0-3]?\d)(?:st|nd|rd|th)?\b", re.sub(r"\b(19|20)\d\d\b", " ", s))
    month = next((n for name, n in _MONTH.items() if re.search(rf"\b{name[:3]}[a-z]*\b", s)), None)
    if not (month and day):
        raise ToolError(f"cannot read the date {text!r}; use YYYY-MM-DD")
    md = f"-{month:02d}-{int(day.group(1)):02d}"
    return f"{year.group(0)}{md}" if year else md


def _local_time(utc: str, c: dict) -> str:
    """A UTC time in the record's own zone, as answers state it: '22:15 PDT on 23 July 2028'.
    The zone comes from the record's publication time (local and UTC)."""
    month = "January February March April May June July August September October November December".split()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", utc or ""):  # a day with no time of day
        d = datetime.strptime(utc, "%Y-%m-%d")
        return f"{d.day} {month[d.month - 1]} {d.year}"
    try:
        u = datetime.strptime(utc[:16], "%Y-%m-%dT%H:%M")
    except ValueError:
        return utc
    loc, pub = str(c.get("published_local") or ""), str(c.get("published_utc") or "")
    m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s*([A-Z]{2,5})?", loc)
    if not (m and pub):
        return utc
    offset = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M") - datetime.strptime(pub[:16], "%Y-%m-%dT%H:%M")
    t = u + offset
    return f"{t:%H:%M} {m.group(2) or ''} on {t.day} {month[t.month - 1]} {t.year}".replace("  ", " ")


def _event_line(e: dict) -> str:
    bits = [f"[{e['id']}] {_short_title(e.get('title', ''))}"]
    if _present(e.get("venue")):
        bits.append(str(e["venue"]))
    if _present(e.get("date_raw")):
        bits.append(str(e["date_raw"]))
    counts = []
    for k in ("competitors", "teams", "nations"):
        if _present(e.get(k)):
            counts.append(f"{e[k]} {k}")
    bits.append(", ".join(counts) if counts else "no competitor/nation figures")
    if _present(e.get("win_value")):
        bits.append(f"winning mark {e['win_value']}")
    bits.append(_medals(e))
    line = " | ".join(bits)
    linked, _ = _linked_sources(e.get("sources"))
    return f"{line}\n    {linked}" if linked else line


def _event_short(e: dict) -> str:
    """An event in a long list: its name, nations figure and winner."""
    gold = _medals({k: v for k, v in e.items() if k.startswith("gold")})
    nations = f" | {e['nations']} nations" if _present(e.get("nations")) else ""
    linked = " | has source records" if e.get("sources") else ""
    return f"[{e['id']}] {_short_title(e.get('title', ''))}{nations} | {gold}{linked}"


def unnest(args: dict, params: set[str]) -> dict:
    """Tool arguments as meant. The model sometimes nests a whole call's arguments
    in one of them (event={"event": ..., "sport": ..., "year": ...}); taken literally, that is an event named after a dict, which
    matches nothing and reads as "not in the corpus". A dict value whose keys are
    this tool's parameters is lifted into the call (keys given at the top level
    win); empty values are dropped."""
    out = {k: v for k, v in args.items() if not isinstance(v, dict) and v not in (None, "")}
    for k, v in args.items():
        if isinstance(v, dict) and v and set(v) <= params:
            for inner, value in v.items():
                if value not in (None, "") and inner not in out:
                    out[inner] = value
        elif isinstance(v, dict) and v:
            out[k] = v  # not a nested call: left for the tool to refuse
    return out


class Tools:
    """All tools over one TigerGraph connection."""

    def __init__(self, tg: TG):
        self.tg = tg
        self.sports: dict[str, str] = {}
        self.games: list[tuple[int, str]] = []

    # ── vocabulary, read once from the graph ────────────────────────────────
    def load_vocabulary(self) -> None:
        self.tg.context = {"qid": "session", "step": 0, "tool": "vocabulary"}
        try:
            call = self.tg.query("vocabulary", {})
        finally:
            self.tg.context = {}
        self.sports = {fold(r["name"]): r["name"] for r in _rows(call.result, "sports")}
        self.games = sorted((int(r["year"]), r["season"]) for r in _rows(call.result, "games"))

    def vocabulary_text(self) -> str:
        sports = ", ".join(sorted(self.sports.values()))
        by_season: dict[str, list[int]] = defaultdict(list)
        for y, s in self.games:
            by_season[s].append(y)
        games = "; ".join(f"{s}: {', '.join(map(str, ys))}" for s, ys in sorted(by_season.items()))
        return f"Sports: {sports}.\nGames with event articles: {games}."

    # ── dispatch ─────────────────────────────────────────────────────────────
    def run(self, name: str, args: dict, trace: Trace) -> ToolOutput:
        fn = getattr(self, f"t_{name}", None)
        if fn is None or not isinstance(args, dict):
            return ToolOutput(f"unknown tool {name!r} or bad args", status="error")
        try:
            return fn(trace, **unnest(args, set(inspect.signature(fn).parameters) - {"trace"}))
        except ToolError as exc:
            return ToolOutput(f"error: {exc}", status="error")
        except TypeError as exc:
            return ToolOutput(f"error: bad arguments for {name}: {exc}", status="error")
        except TigerGraphUnavailable:
            raise  # an outage is not an empty result
        except Exception as exc:  # a failed TigerGraph call is reported, never hidden
            return ToolOutput(f"error: {type(exc).__name__}: {str(exc)[:300]}", status="error")

    # ── argument normalisation ──────────────────────────────────────────────
    def _sport(self, sport: str | None) -> str:
        if not sport:
            return ""
        f = fold(sport)
        if f in self.sports:
            return f
        close = [k for k in self.sports if f in k or k in f]
        if len(close) == 1:
            return close[0]
        raise ToolError(f"unknown sport {sport!r}; sports are: {', '.join(sorted(self.sports.values()))}")

    @staticmethod
    def _season(season: str | None) -> str:
        if not season:
            return ""
        s = season.strip().capitalize()
        if s not in ("Summer", "Winter"):
            raise ToolError("season must be Summer or Winter")
        return s

    @staticmethod
    def _years(year=None, year_from=None, year_to=None) -> tuple[int, int]:
        if year not in (None, ""):
            y = _int(year)
            return y, y
        return (_int(year_from) or 0), (_int(year_to) or 9999)

    @staticmethod
    def _span(y0: int, y1: int) -> str:
        """A year filter as words ('' when there is none)."""
        if (y0, y1) == (0, 9999):
            return ""
        return f"{y0}" if y0 == y1 else f"up to {y1}" if not y0 else f"from {y0}" if y1 == 9999 else f"{y0}-{y1}"

    def _unfiltered(self, trace: Trace, tool: str, query: str, params: dict) -> dict | None:
        """The same query without its year filter, so a result can say what the filter left
        out: a model that adds years a question never set ("across the corpus" searched
        from 2000) otherwise reads a shortened history as the whole one."""
        if (params["year_from"], params["year_to"]) == (0, 9999):
            return None
        return trace.tg_query(tool, query, {**params, "year_from": 0, "year_to": 9999}).result

    def _event_words(self, event: str | None, sport: str = "") -> list[str]:
        drop = set(FILLER) | set(words(sport))
        return query_words(event, frozenset(drop))

    # ── Olympic events ───────────────────────────────────────────────────────
    def t_find_events(self, trace: Trace, sport=None, season=None, year=None, year_from=None,
                      year_to=None, event=None, noc=None, noc_medal="gold", sort_by=None,
                      order="asc", limit=60) -> ToolOutput:
        sp = self._sport(sport)
        y0, y1 = self._years(year, year_from, year_to)
        sort_by = (sort_by or "").lower()
        if sort_by not in ("", "nations", "competitors", "year"):
            raise ToolError("sort_by must be nations, competitors or year")
        params = {"sport": sp, "season": self._season(season), "year_from": y0, "year_to": y1,
                  "name_words": self._event_words(event, sp), "noc": (noc or "").upper(),
                  "noc_medal": (noc_medal or "gold").lower(),
                  "sort_by": "" if sort_by == "year" else sort_by,
                  "ascending": str(order).lower() != "desc", "lim": 60}
        shown_max = min(_int(limit) or 60, 60)
        call = trace.tg_query("find_events", "find_events", params)
        events = _rows(call.result, "events")
        matched = _val(call.result, "matched", 0)
        if not events:
            return self._no_events(trace, params)
        key = params["sort_by"]
        n_words = len(params["name_words"])

        def extra(e):  # words in the event's name beyond those asked for
            return len(str(e.get("words", "")).split()) - n_words if n_words else 0
        if key:
            events.sort(key=lambda e: e["id"])  # ties in a fixed order: TigerGraph returns them in any
            events.sort(key=lambda e: (e.get(key, -1), e.get("year", 0)), reverse=not params["ascending"])
        else:
            # Exact names first: an event before the relay over the same distance.
            events.sort(key=lambda e: (extra(e) > 0, e.get("year", 0), e.get("title", "")))
        near = [e for e in events if extra(e) > 0] if n_words and not key else []
        if near and len(near) < len(events):
            events = [e for e in events if extra(e) == 0]
        if key:  # every event tied for first is shown, whatever the limit
            shown_max = max(shown_max, sum(e.get(key) == events[0].get(key) for e in events))
        events = events[:shown_max]
        head = f"{matched} event(s) matched {self._describe(params)}"
        if key:
            with_value = _val(call.result, "with_value", 0)
            head += (f"; {with_value} have a {key} figure ({matched - with_value} do not and are "
                     f"left out of the ranking); sorted by {key} {'ascending' if params['ascending'] else 'descending'}")
            extreme = events[0].get(key)
            tied = [e for e in events if e.get(key) == extreme]
            head += f"; {'lowest' if params['ascending'] else 'highest'} {key} = {extreme} ({len(tied)} event(s))"
        if len(events) < matched:
            head += f"; showing {len(events)}"
        shown_sources: list[str] = []
        if len(events) == 1:  # one event: the resolution of its disputed facts, then its records in full
            linked, shown_sources = _linked_sources(events[0].get("sources"), "source records about this event",
                                                    inline=True)
            block, resolved_ids = (self._resolution_block(trace, "find_events", events[0]["id"])
                                   if events[0].get("sources") else ("", []))
            shown_sources += resolved_ids
            lines = [head, _event_line({**events[0], "sources": []})] + [x for x in (block, linked) if x]
        else:
            lines = [head] + [_event_line(e) for e in events]
            if sum(len(x) + 1 for x in lines) > RESULT_CHARS:
                # A list too long to fit would lose its last events: keep every event, with less on each.
                lines = [head + "; short form, so that every event fits (narrow the call for venue, date, "
                                "silver, bronze and source records)"] + [_event_short(e) for e in events]
        if near and events and extra(events[0]) == 0:
            lines.append("Not shown, longer names that also contain these words: " + "; ".join(
                sorted({f"{e.get('event_name')} ({e.get('year')})" for e in near})[:15]))
        return ToolOutput("\n".join(lines), [e["id"] for e in events] + shown_sources)

    def _no_events(self, trace: Trace, params: dict) -> ToolOutput:
        """An empty lookup, with the names of the events that do exist under the
        broader filters, so "not in the corpus" rests on evidence rather than on
        one failed spelling."""
        msg = f"no events matched {self._describe(params)}"
        if not (params.get("name_words") or params.get("noc")):
            return ToolOutput(msg, status="empty")
        if not (params.get("sport") or params.get("year_from") or params.get("year_to", 9999) != 9999):
            return ToolOutput(msg + ". Add a sport or year to list the events the corpus has articles for.", status="empty")
        broad = {**params, "name_words": [], "noc": "", "sort_by": "", "lim": 120}
        call = trace.tg_query("find_events", "find_events", broad)
        rows = sorted(_rows(call.result, "events"), key=lambda e: (e.get("year", 0), e.get("title", "")))
        # Say what the corpus lacks, not what happened: "no events at all" was read as
        # "the event was not held" for a Games whose articles are simply not in the corpus.
        if not rows:
            return ToolOutput(msg + f"; the corpus has no event article at all {self._describe(broad)}. "
                              "That says only that the corpus does not record it, not that the event "
                              "was not held", status="empty")
        names = sorted({f"{e.get('event_name')} ({e.get('sport')} {e.get('year')})" for e in rows})
        return ToolOutput(f"{msg}. The {len(names)} event(s) with an article in the corpus "
                          f"{self._describe(broad)}: " + "; ".join(names), status="empty")

    def _resolve_events(self, trace: Trace, tool: str, sport=None, season=None, year=None,
                        event=None) -> list[dict]:
        """Events named by sport, Games and event name, best name match first."""
        # The model often writes the Games into the event's
        # name; read a year and season from it when not given apart.
        if year in (None, "") and event:
            m = re.search(r"\b(1[89]\d\d|20\d\d)\b", str(event))
            year = m.group(1) if m else None
        if not season and event:
            m = re.search(r"\b(summer|winter)\b", str(event), re.I)
            season = m.group(1) if m else None
        sp = self._sport(sport)
        y0, y1 = self._years(year)
        name_words = self._event_words(event, sp)
        if not name_words:
            raise ToolError("give doc_id/event_id, or event (with sport and year)")
        params = {"sport": sp, "season": self._season(season), "year_from": y0, "year_to": y1,
                  "name_words": name_words, "noc": "", "noc_medal": "gold", "sort_by": "",
                  "ascending": True, "lim": 20}
        call = trace.tg_query(tool, "find_events", params)
        rows = _rows(call.result, "events")
        if not rows:
            return []
        extra = {e["id"]: len(str(e.get("words", "")).split()) - len(name_words) for e in rows}
        best = min(extra.values())
        return sorted((e for e in rows if extra[e["id"]] == best), key=lambda e: e.get("year", 0))

    @staticmethod
    def _describe(p: dict) -> str:
        bits = []
        if p.get("sport"):
            bits.append(f"sport={p['sport']}")
        if p.get("season"):
            bits.append(f"season={p['season']}")
        if p.get("year_from", 0) or p.get("year_to", 9999) != 9999:
            y0, y1 = p.get("year_from", 0), p.get("year_to", 9999)
            bits.append(f"year={y0}" if y0 == y1 else f"years={y0 or '…'}-{y1 if y1 != 9999 else '…'}")
        if p.get("name_words"):
            bits.append(f"event words={' '.join(p['name_words'])}")
        if p.get("noc"):
            bits.append(f"{p.get('noc_medal', 'gold')} won by {p['noc']}")
        return "(" + ", ".join(bits) + ")" if bits else "(no filters)"

    def t_medal_table(self, trace: Trace, sport=None, season=None, year=None, year_from=None,
                      year_to=None, event=None, medal="gold", group_by="noc",
                      individual_only=False, min_count=1) -> ToolOutput:
        sp = self._sport(sport)
        y0, y1 = self._years(year, year_from, year_to)
        group_by = "athlete" if str(group_by).lower().startswith("athlete") else "noc"
        medal = (medal or "gold").lower()
        if medal not in ("gold", "silver", "bronze", "any"):
            raise ToolError("medal must be gold, silver, bronze or any")
        params = {"sport": sp, "season": self._season(season), "year_from": y0, "year_to": y1,
                  "name_words": self._event_words(event, sp), "medal": medal,
                  "group_by": group_by, "individual_only": bool(individual_only)}
        call = trace.tg_query("medal_table", "medal_table", params)
        scanned = _val(call.result, "events_scanned", 0)
        groups: dict[str, list[str]] = _val(call.result, "groups", {}) or {}
        names = {k: (sorted(v)[0] if isinstance(v, list) and v else str(v))
                 for k, v in (_val(call.result, "names", {}) or {}).items()}
        events = {e["id"]: e for e in _rows(call.result, "events")}
        if not groups:
            return ToolOutput(f"{scanned} event(s) matched {self._describe(params)}; no {medal} medals found",
                              status="empty")
        min_count = _int(min_count) or 1
        ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), names.get(kv[0], kv[0])))
        kept = [(k, v) for k, v in ranked if len(v) >= min_count]
        what = "medals" if medal == "any" else f"{medal} medals"
        lines = [f"{what} per {'nation' if group_by == 'noc' else 'athlete'} over {scanned} event(s) "
                 f"{self._describe(params)}: {len(groups)} {'nations' if group_by == 'noc' else 'athletes'} "
                 f"won at least one" + (f"; {len(kept)} have {min_count} or more" if min_count > 1 else "")]
        top = len(kept[0][1]) if kept else 0
        cited: list[str] = []
        # About 60 characters an event: when the first 8 groups' events would not fit, only the leaders' are listed.
        detailed = 8 if sum(len(v) for _, v in kept[:8]) * 60 < RESULT_CHARS else 0
        for i, (k, keys) in enumerate(kept[:25]):
            label = names.get(k, k)
            entry = f"{label}: {len(keys)}"
            if i < detailed or len(keys) == top:
                items = []
                for key in sorted(keys, key=lambda s: (events.get(s.split('|')[0], {}).get("year", 0), s)):
                    eid, colour = key.split("|")
                    ev = events.get(eid, {})
                    tag = f" {colour}" if medal == "any" else ""
                    items.append(f"{ev.get('event_name', eid)} {ev.get('year', '')}{tag} [{eid}]")
                    cited.append(eid)
                entry += " — " + "; ".join(items)
            lines.append(entry)
        if len(kept) > 25:
            rest = kept[25:25 + MAX_SHORT_GROUPS]
            lines.append("also: " + "; ".join(f"{names.get(k, k)}: {len(v)}" for k, v in rest))
            if len(kept) > 25 + len(rest):
                lines.append(f"… {len(kept) - 25 - len(rest)} more with no more than these")
        ties = [names.get(k, k) for k, v in kept if len(v) == top]
        lines.append(f"Most: {', '.join(ties)} with {top}" + (" (tie)" if len(ties) > 1 else ""))
        return ToolOutput("\n".join(lines), cited)

    def t_repeat_winners(self, trace: Trace, sport=None, season=None, event=None, medal="gold",
                         individual_only=True, min_editions=2) -> ToolOutput:
        sp = self._sport(sport)
        params = {"sport": sp, "season": self._season(season),
                  "name_words": self._event_words(event, sp), "medal": (medal or "gold").lower(),
                  "individual_only": bool(individual_only), "min_editions": _int(min_editions) or 2}
        call = trace.tg_query("repeat_winners", "repeat_medalists", params)
        athletes = _rows(call.result, "athletes")
        series = {s["id"]: s for s in _rows(call.result, "series")}
        if not athletes:
            return ToolOutput(f"no athlete won {params['medal']} in the same event at "
                              f"{params['min_editions']}+ Games {self._describe(params)}", status="empty")
        lines = [f"Athletes with {params['medal']}{' (i.e. won)' if params['medal'] == 'gold' else ''} "
                 f"in the same event at {params['min_editions']} or more "
                 f"Games {self._describe(params)}"
                 + (", individual events only" if params["individual_only"] else "") + ":"]
        cited = []
        for a in sorted(athletes, key=lambda r: r.get("name", "")):
            for sid, years in sorted((a.get("years") or {}).items()):
                if len(years) < params["min_editions"]:
                    continue
                docs = sorted((a.get("docs") or {}).get(sid, []))
                s = series.get(sid, {})
                lines.append(f"{a.get('name')} — {s.get('sport', '')} {s.get('name', sid)} "
                             f"({s.get('season', '')}): {', '.join(map(str, sorted(years)))} "
                             + " ".join(f"[{d}]" for d in docs))
                cited += docs
        return ToolOutput("\n".join(lines), cited)

    def t_event_history(self, trace: Trace, event=None, sport=None, season=None, year_from=None,
                        year_to=None) -> ToolOutput:
        sp = self._sport(sport)
        name_words = self._event_words(event, sp)
        if not name_words:
            raise ToolError("event is required, e.g. \"men's 100 metres\"")
        y0, y1 = self._years(None, year_from, year_to)
        params = {"sport": sp, "season": self._season(season), "name_words": name_words,
                  "year_from": y0, "year_to": y1}
        call = trace.tg_query("event_history", "event_history", params)
        series = _rows(call.result, "series")
        editions = _rows(call.result, "editions")
        if not series:
            return ToolOutput(f"no event name shares a word with {self._describe(params)}", status="empty")
        if (_val(call.result, "words_matched", 0) or 0) < len(name_words):
            return ToolOutput(
                f"no event name contains all of {name_words}; the closest names (matching "
                f"{_val(call.result, 'words_matched', 0)} of {len(name_words)} words) are: " + "; ".join(
                    f"{x.get('sport')} – {x.get('name')} ({x.get('season')})" for x in series)
                + ". Call again with the exact name if one of these is the event meant.", status="empty")
        maxes = _val(call.result, "max_nations", {}) or {}
        mins = _val(call.result, "min_nations", {}) or {}
        by_series: dict[str, list[dict]] = defaultdict(list)
        for e in editions:
            by_series[e.get("series_id")].append(e)
        # The closest name wins: the fewest words beyond the ones asked for.
        extra = {s["id"]: len(str(s.get("words", "")).split()) - len(name_words) for s in series}
        best = min(extra.values())
        chosen = [s for s in series if extra[s["id"]] == best][:3]
        others = [s for s in series if extra[s["id"]] != best]
        lines, cited = [], []
        span = self._span(y0, y1)
        whole = _rows(self._unfiltered(trace, "event_history", "event_history", params), "editions") if span else []
        for s in chosen:
            rows = sorted(by_series.get(s["id"], []), key=lambda e: e.get("year", 0))
            lines.append(f"{s.get('sport')} – {s.get('name')} ({s.get('season')}): "
                         f"{len(rows)} edition(s) in the corpus" + (f" in the years asked for ({span})" if span else ""))
            outside = sorted((e for e in whole if e.get("series_id") == s["id"] and not y0 <= (e.get("year") or 0) <= y1),
                             key=lambda e: e.get("year", 0))
            if outside:
                lines.append(f"  NOT in this list, outside the years asked for: {len(outside)} more edition(s) ("
                             + ", ".join(f"{e.get('year')}" + (f": {e.get('nations')} nations"
                                                               if _present(e.get("nations")) else "") for e in outside)
                             + "); the whole history needs no year_from/year_to")
            for e in rows:
                lines.append(f"  {e.get('year')}: " + _event_line(e).split("] ", 1)[1].split(" | ", 1)[-1]
                             + f" [{e['id']}]")
                cited.append(e["id"])
            mx, mn = maxes.get(s["id"]), mins.get(s["id"])
            stated = [e for e in rows if _present(e.get("nations"))]
            if stated and mx is not None:
                at_max = [str(e["year"]) for e in stated if e.get("nations") == mx]
                at_min = [str(e["year"]) for e in stated if e.get("nations") == mn]
                lines.append(f"  most nations: {mx} in {', '.join(at_max)}; fewest nations: {mn} in {', '.join(at_min)}"
                             f" (over the {len(stated)} edition(s) that state a nations figure"
                             + (", in the years asked for only" if span else "") + ")")
            missing = [str(e["year"]) for e in rows if not _present(e.get("nations"))]
            if missing:
                lines.append(f"  no nations figure stated for: {', '.join(missing)}")
        if others:
            lines.append("Also matched (longer names): " + "; ".join(
                f"{s.get('sport')} – {s.get('name')} ({s.get('season')})" for s in others[:8]))
        return ToolOutput("\n".join(lines), cited)

    def t_athlete_medals(self, trace: Trace, name=None, year_from=None, year_to=None,
                         include_team=False) -> ToolOutput:
        name_words = query_words(name, frozenset())
        if not name_words:
            raise ToolError("name is required")
        y0, y1 = self._years(None, year_from, year_to)
        params = {"name_words": name_words, "year_from": y0, "year_to": y1}
        call = trace.tg_query("athlete_medals", "athlete_medals", params)
        athletes = _rows(call.result, "athletes")
        medals = _val(call.result, "medals", []) or []
        placings = _val(call.result, "placings", []) or []
        matched = _val(call.result, "athletes_matched", 0)
        if not athletes:
            return ToolOutput(f"no athlete named {' '.join(name_words)!r} in the graph", status="empty")
        lines = []
        if matched > len(athletes):
            lines.append(f"{matched} athletes match; showing {len(athletes)}. Use the full name.")
        span = self._span(y0, y1)
        whole = (_val(self._unfiltered(trace, "athlete_medals", "athlete_medals", params), "medals", []) or []
                 ) if span else []
        cited = []
        for a in sorted(athletes, key=lambda r: r.get("name", "")):
            outside = sorted({m["event_year"] for m in whole
                              if m["athlete_id"] == a["id"] and not y0 <= m["event_year"] <= y1})
            if outside:
                n = sum(1 for m in whole if m["athlete_id"] == a["id"] and not y0 <= m["event_year"] <= y1)
                lines.append(f"{a.get('name')}: NOT in this list, outside the years asked for ({span}): {n} more "
                             f"medal(s), in {', '.join(map(str, outside))}; the whole record needs no year_from/year_to")
            mine = sorted((m for m in medals if m["athlete_id"] == a["id"]),
                          key=lambda m: (m["event_year"], m["title"]))
            places = sorted((p for p in placings if p["athlete_id"] == a["id"]),
                            key=lambda p: (p["event_year"], p["title"]))
            solo = [m for m in mine if not (m["team_size"] > 1 or m["team_event"])]
            team = [m for m in mine if m["team_size"] > 1 or m["team_event"]]
            lines.append(f"{a.get('name')}: {len(solo)} medal(s) in individual events, "
                         f"{len(team)} in team events")
            for m in solo:
                lines.append(f"  {m['event_year']} {m['sport']} – {m['event_name']}: {m['colour']} "
                             f"({m['noc']}) [{m['event_id']}]")
                cited.append(m["event_id"])
            if team and not include_team:
                # State the rule, not an invitation: an open hint ("if the question asks
                # about them") reads "which medals" as including team medals.
                lines.append(f"  not part of this list: {len(team)} team-event medal(s) (relays, team "
                             f"competitions); an athlete's medals are their individual events, so they are "
                             f"listed only for a question that names team or relay events (include_team=true)")
                team = []
            if team:
                lines.append("  team events (the athlete is one of the names in the medal cell; part of the "
                             "answer only if the question names team or relay events):")
            for m in team:
                lines.append(f"    {m['event_year']} {m['sport']} – {m['event_name']}: {m['colour']} "
                             f"({m['noc'] or 'no NOC stated'}; {m['team_size']} names) [{m['event_id']}]")
                cited.append(m["event_id"])
            if places:
                lines.append("  results-table placings: " + "; ".join(
                    f"{p['event_year']} {_short_title(p['title']).split(' – ', 1)[-1]}: {p['place']} "
                    f"({p['noc']}{', ' + p['mark'] if p['mark'] else ''}) [{p['event_id']}]" for p in places))
                cited += [p["event_id"] for p in places]
            mine_src = [r for r in (_val(call.result, "source_records", []) or [])
                        if str(r).split(" | ", 1)[0] == a.get("name")]
            linked, shown = _linked_sources(mine_src, "source records mentioning this athlete",
                                            inline=len(athletes) == 1)
            if linked:
                lines.append("  " + linked)
                cited += shown
        return ToolOutput("\n".join(lines), cited)

    def t_games_step(self, trace: Trace, year=None, season=None, direction="next", steps=1) -> ToolOutput:
        y = _int(year)
        if y is None:
            raise ToolError("year is required")
        params = {"year": y, "season": self._season(season) or "Summer",
                  "direction": "previous" if str(direction).lower().startswith("prev") else "next",
                  "steps": _int(steps) or 1}
        call = trace.tg_query("games_step", "games_step", params)
        reached = _rows(call.result, "reached")
        editions = sorted(int(r["year"]) for r in _rows(call.result, "editions_in_corpus"))
        tail = f"{params['season']} Games in the corpus: {', '.join(map(str, editions))}."
        if not reached:
            return ToolOutput(f"no {params['direction']} edition {params['steps']} step(s) from "
                              f"{y} {params['season']} in the corpus. {tail}", status="empty")
        r = reached[0]
        return ToolOutput(f"{params['direction']} edition {params['steps']} step(s) from {y} "
                          f"{params['season']}: {r.get('year')} {r.get('season')} ({r.get('name')}). {tail}")

    # ── documents and text ──────────────────────────────────────────────────
    def t_read_document(self, trace: Trace, doc_id=None, focus=None, max_tokens=1600, sport=None,
                        season=None, year=None, event=None) -> ToolOutput:
        prefix = ""
        if not doc_id:
            found = self._resolve_events(trace, "read_document", sport, season, year, event)
            if not found:
                return ToolOutput(f"no event article matches event={event!r} sport={sport!r} year={year!r}",
                                  status="empty")
            if len(found) > 1:
                return ToolOutput("several event articles match; pass one doc_id: " + "; ".join(
                    f"[{e['id']}] {e.get('title')}" for e in found[:10]), [e["id"] for e in found[:10]],
                    status="empty")
            doc_id = found[0]["id"]
            prefix = f"(resolved to [{doc_id}])\n"
        call = trace.tg_query("read_document", "doc_chunks", {"doc_id": str(doc_id), "max_chunks": 400})
        docs = _rows(call.result, "doc")
        chunks = sorted(_rows(call.result, "chunks"), key=lambda c: c.get("ordinal", 0))
        if not docs:
            return ToolOutput(f"no document {doc_id}", status="empty")
        d = docs[0]
        head = f"[{doc_id}] {d.get('title')} (kind {d.get('kind')}, ~{d.get('approx_tokens')} tokens)"
        linked, linked_ids = _linked_sources(_val(call.result, "source_records", []),
                                             "source records about this event", inline=True)
        if linked:
            block, resolved_ids = self._resolution_block(trace, "read_document", str(doc_id))
            head += "".join(f"\n{x}" for x in (block, linked) if x)
            linked_ids += resolved_ids
        budget_chars = int(_int(max_tokens) or 1600) * 4
        if sum(len(c.get("text", "")) for c in chunks) <= budget_chars + 400:
            body = _join_chunks([c["text"] for c in chunks])
            return ToolOutput(f"{prefix}{head}\n{body}", [doc_id] + linked_ids)
        focus_w = [w for w in query_words(focus, FILLER | _STOP) if len(w) > 1]
        scored = []
        for c in chunks:
            t = fold(c.get("text", ""))
            present = [w for w in focus_w if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", t)]
            scored.append((len(present), -c["ordinal"], c))
        picked = {0}
        for score, _, c in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True):
            if score == 0 or sum(len(chunks[i]["text"]) for i in picked) > budget_chars:
                break
            picked.add(c["ordinal"])
        parts = [f"--- passage {i} of {len(chunks)} ---\n{chunks[i]['text']}" for i in sorted(picked)
                 if i < len(chunks)]
        return ToolOutput(f"{prefix}{head}; showing the opening and the passages matching the focus "
                          f"({', '.join(focus_w) or 'none'})\n" + "\n".join(parts), [doc_id] + linked_ids)

    @staticmethod
    def _search_words(terms) -> list[str]:
        """Folded words of the terms: the model often passes a phrase as one term."""
        if isinstance(terms, str):
            terms = [terms]
        out: list[str] = []
        drop = _STOP | {"the", "a", "an", "of", "in", "at"}
        for t in terms or []:
            for w in words(t):
                if w not in drop and w not in out:
                    out.append(w)
        return out

    def t_text_search(self, trace: Trace, terms=None, kind=None, limit=6) -> ToolOutput:
        """Hybrid retrieval: word matches fused with vector similarity.

        Two rankings of documents, both from TigerGraph: passages by how many of
        the words they contain as whole words (`text_search`), and passages by
        embedding similarity to the same words (`vector_search`). They are fused
        by reciprocal rank (score = sum of 1 / (60 + rank)), so a passage that
        paraphrases the question still surfaces, and exact names still win. When only
        a few documents contain every word, all of them are shown: one was dropped
        for passages that are merely similar, with nothing to say it existed. A `kind` filter that hides every
        word match is dropped for both rankings, and the result says so.
        """
        folded = self._search_words(terms)
        if not folded:
            raise ToolError("terms is required (a few distinctive words)")
        kind = (kind or "").lower()

        def whole_words(c: dict) -> int:
            text = fold(f"{c.get('title', '')} {c.get('text', '')}")
            return sum(1 for w in folded if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text))

        call = trace.tg_query("text_search", "text_search",
                              {"terms": folded, "kind": kind, "min_hits": 1, "lim": 60})
        chunks = _rows(call.result, "chunks")
        note = ""
        # A kind filter is a guess about where the answer is (who directed a
        # film may be answered in a person article, not the film's). When no
        # passage of that kind has every word, every kind is searched too.
        if kind and not any(whole_words(c) == len(folded) for c in chunks):
            call = trace.tg_query("text_search", "text_search",
                                  {"terms": folded, "kind": "", "min_hits": 1, "lim": 60})
            seen = {c["id"] for c in chunks}
            chunks += [c for c in _rows(call.result, "chunks") if c["id"] not in seen]
            note, kind = f" (no {kind} passage has every word; all kinds searched too)", ""

        # word ranking: whole-word matches first, then substring matches
        best: dict[str, tuple[int, int, dict]] = {}
        for c in chunks:
            whole = whole_words(c)
            key = (whole, int(c.get("hits", 0)))
            if c["doc_id"] not in best or key > best[c["doc_id"]][:2]:
                best[c["doc_id"]] = (*key, c)
        lexical = [d for d, v in sorted(best.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0])) if v[0] > 0]

        hits, scores = self._vector(trace, " ".join(folded), kind, 8)
        semantic = list(dict.fromkeys(h["doc_id"] for h in hits))
        first_hit = {}
        for h in hits:
            first_hit.setdefault(h["doc_id"], h)

        fused: dict[str, float] = defaultdict(float)
        for ranking in (lexical, semantic):
            for rank, d in enumerate(ranking):
                fused[d] += 1.0 / (60 + rank)
        top = sorted(fused, key=lambda d: (-fused[d], d))[:_int(limit) or 6]
        full = [d for d in lexical if best[d][0] == len(folded)]
        if len(full) <= FULL_MATCHES_SHOWN:
            top += [d for d in full if d not in top]
        if not top:
            return ToolOutput(f"nothing matches {folded}{note}", status="empty")
        lines = [f"{len(lexical)} document(s) contain some of {folded} as whole words{note}; "
                 f"ranked together with vector similarity (best first)"]
        hidden = len([d for d in full if d not in top])
        if hidden:
            lines.append(f"{hidden} more document(s) contain every word; add a distinctive word to see them")
        for d in top:
            if d in best and best[d][0] > 0:
                whole, _, c = best[d]
                how = f"{whole}/{len(folded)} words"
                if d in first_hit:
                    how += f", similarity {scores[first_hit[d]['id']]:.2f}"
                lines.append(f"[{d}] {c.get('title')} ({c.get('kind')}; {how}): "
                             f"…{_best_window(c['text'], folded)}…")
            else:
                h = first_hit[d]
                lines.append(f"[{d}] {h.get('title')} ({h.get('kind')}; similar, "
                             f"{scores[h['id']]:.2f}): {h['text'][:600]}")
        return ToolOutput("\n".join(lines), top)

    def _vector(self, trace: Trace, query: str, kind: str, k: int) -> tuple[list[dict], dict[str, float]]:
        """Nearest passages from TigerGraph's vector index, best first, with similarities."""
        from agentic.ingest.vectors import embed_query
        started, ts = time.perf_counter(), now_iso()
        qv = embed_query(str(query))
        trace.local("embed_query", started, ts, model="BAAI/bge-small-en-v1.5", dims=len(qv))
        call = trace.tg_query("semantic_search", "vector_search", {"qv": qv, "k": k, "kind": kind})
        hits = _rows(call.result, "hits")
        dist = _val(call.result, "distances", {}) or {}
        hits.sort(key=lambda h: dist.get(h["id"], 1.0))
        return hits, {h["id"]: 1.0 - float(dist.get(h["id"], 1.0)) for h in hits}

    def t_semantic_search(self, trace: Trace, query=None, kind=None, k=5) -> ToolOutput:
        if not query:
            raise ToolError("query is required")
        hits, scores = self._vector(trace, str(query), (kind or "").lower(), min(_int(k) or 5, 10))
        if not hits:
            return ToolOutput("no similar passages", status="empty")
        lines = [f"{len(hits)} most similar passages to {query!r}" + (f" (kind {kind})" if kind else "")]
        for h in hits:
            lines.append(f"[{h['doc_id']}] {h.get('title')} ({h.get('kind')}, similarity {scores[h['id']]:.2f}): "
                         f"{h['text'][:900]}")
        return ToolOutput("\n".join(lines), list(dict.fromkeys(h["doc_id"] for h in hits)))

    def t_source_records(self, trace: Trace, event_id=None, athlete=None, terms=None,
                         published_on=None, sport=None, year=None, event=None) -> ToolOutput:
        """Source records in scope (an event or an athlete), or found by words and date.

        A scope returns every record about the event or mentioning the athlete,
        oldest first, with the words and date used only to mark which records
        match them: the record that settles a dispute rarely repeats the
        question's words. Without a scope, a search that finds nothing is
        relaxed one filter at a time (the date, then the words), and the result
        says which filter was dropped.
        """
        words_ = self._search_words(terms)
        date = parse_date(published_on)
        athlete_w = query_words(athlete, frozenset())
        event_ids = [event_id] if event_id else []
        if not event_id and event:
            event_ids = [e["id"] for e in self._resolve_events(trace, "source_records", sport, None,
                                                                 year or 2028, event)][:3]
            if not event_ids:
                return ToolOutput(f"no event matches event={event!r}; try athlete or terms",
                                  status="empty")
        scoped = bool(event_ids or athlete_w)

        def fetch(ws: list[str], d: str) -> dict[str, dict]:
            found: dict[str, dict] = {}
            for eid in event_ids or [""]:
                params = {"event_id": eid, "athlete_words": athlete_w, "terms": ws, "published_on": d}
                call = trace.tg_query("source_records", "sources", params)
                for r in _rows(call.result, "records"):
                    found[r["id"]] = r
            return found

        records = fetch(words_, date)
        note = ""
        if not records and not scoped and date and words_:
            records, note = fetch(words_, ""), f"nothing published on {date} contains these words; date dropped"
        if not records and not scoped and date and words_:
            records, note = fetch([], date), f"no record contains {words_}; showing records published on {date}"
        if not records:
            scope = (f"event {', '.join(event_ids)}" if event_ids else "") + (f" athlete {athlete}" if athlete_w else "")
            if scoped:
                return ToolOutput(f"no source records are linked to {scope.strip()} in the graph; "
                                  f"text_search can still find records that name it differently", status="empty")
            return ToolOutput(f"no source records match words {words_ or '-'} published {date or '-'}",
                              status="empty")
        ranked = sorted(records.values(), key=lambda r: (r.get("published_utc", ""), r["id"]))
        if not scoped and len(ranked) > 10:  # an unscoped word search: keep the best matches
            keep = {r["id"] for r in sorted(ranked, key=lambda r: -int(r.get("thits", 0)))[:10]}
            ranked = [r for r in ranked if r["id"] in keep]
        head = f"{len(ranked)} source record(s){' in scope' if scoped else ''}, oldest first"
        if note:
            head += f" ({note})"
        lines = [head + ":"]

        def show(r: dict) -> str:
            marks = []
            if words_:
                marks.append(f"contains {int(r.get('thits', 0))}/{len(words_)} of the words")
            if date:
                marks.append("published on the date asked" if date in str(r.get("published_local", ""))
                             else "published on another date")
            about = "; ".join(sorted(r.get("about") or [])) or "no linked event"
            return (f"[{r['id']}] published {r.get('published_local')} ({r.get('published_utc')}) | "
                    f"publisher: {r.get('publisher')} | signed/certified/binding: "
                    f"{'yes' if r.get('is_signed') else 'no'}"
                    + (f" | {'; '.join(marks)}" if marks else "")
                    + f"\n  title: {r.get('title')}\n  text: {r.get('body')}\n  about: {about}")

        lines += [show(r) for r in ranked]
        # In scope, the resolution of the disputed facts comes first: for an event,
        # all of them; for an athlete, those about the athlete in the events the
        # records are about.
        cited = [r["id"] for r in ranked]
        if scoped:
            targets = event_ids[:2] or sorted({a.split(" = ", 1)[0] for r in ranked for a in r.get("about") or []})[:2]
            subject = () if event_ids else tuple(athlete_w)
            if not event_ids:
                # A record can bear on an athlete's result without naming the athlete
                # (a list that leaves them out), so the event's other records follow.
                others: dict[str, dict] = {}
                for eid in targets:
                    call = trace.tg_query("source_records", "sources", {
                        "event_id": eid, "athlete_words": [], "terms": words_, "published_on": ""})
                    others |= {r["id"]: r for r in _rows(call.result, "records") if r["id"] not in records}
                if others:
                    lines.append(f"{len(others)} other record(s) about the same event(s), not naming the athlete:")
                    rest = sorted(others.values(), key=lambda r: (r.get("published_utc", ""), r["id"]))
                    lines += [show(r) for r in rest]
                    cited += [r["id"] for r in rest]
            at = 1
            for eid in targets:
                block, resolved_ids = self._resolution_block(trace, "source_records", eid, subject)
                if block:
                    lines.insert(at, block)
                    at += 1
                    cited += resolved_ids
        return ToolOutput("\n".join(lines), list(dict.fromkeys(cited)))

    # ── the claims layer ────────────────────────────────────────────────────
    def _event_claims(self, trace: Trace, tool: str, event_id: str) -> tuple[dict, list[dict]]:
        """An event's claims (from its article and its source records), read from TigerGraph."""
        call = trace.tg_query(tool, "event_claims", {"event_id": str(event_id), "attribute": ""})
        ev = (_rows(call.result, "event") or [{}])[0]
        claims = sorted(_rows(call.result, "claims"), key=lambda c: c["id"])  # a fixed order, so ties resolve the same way
        for c in claims:
            c["tier"] = int(c.get("tier") or 0)
            c["event_id"] = str(event_id)  # event-level facts are resolved for the event asked about
        return ev, claims

    @staticmethod
    def _resolution_lines(resolved: list[dict], date: str = "", disputed_only: bool = False,
                          quotes: bool = True, subject_words: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """Rendered facts: the accepted value of each, and every other claim with why it
        differs. disputed_only keeps the facts some source disputes or no record
        establishes; subject_words keeps the facts about one person."""
        def cite(c: dict) -> str:
            pub = c.get("published_local") or ""
            eff = _local_time(c.get("effective_utc") or "", c)
            timing = (f"published {pub}" if pub else "final record") + (f", takes effect {eff}" if eff and pub else "")
            return (f"[{c['source_id']}] {c.get('publisher')} ({c.get('tier_label')}; {timing})"
                    + (f": \"{c.get('quote')}\"" if quotes else ""))

        verdicts = {"not established": "NOT ESTABLISHED by any record",
                    "unconfirmed": "UNCONFIRMED (only provisional or unofficial sources say)"}
        lines: list[str] = []
        shown: list[str] = []
        statements = []
        for r in sorted(resolved, key=lambda r: (not any(o["relation"] == "rejected" for o in r["others"]),
                                                r["attribute"], r["subject"])):
            disputed = bool(any(o["relation"] == "rejected" for o in r["others"]) or r.get("pending")
                            or r["status"] in verdicts)
            if disputed_only and not disputed:
                continue
            if subject_words and not set(subject_words) <= set(words(r["subject"])):
                continue
            acc = r["accepted"]
            if r["attribute"] == "other":
                if not disputed_only:
                    statements.append(f"[{acc['source_id']}] {acc.get('subject') or 'event'}: {acc['value']}")
                    shown.append(acc["source_id"])
                continue
            head = f"{r['attribute']}" + (f" · {r['subject']}" if r["subject"] else "")
            verdict = verdicts.get(r["status"], "=") + (f" {acc['value']}" if r["status"] != "not established" else "")
            lines.append(f"{head}: {verdict} — {cite(acc)}")
            shown.append(acc["source_id"])
            for o in r["others"]:
                c = o["claim"]
                tag = "confirms" if o["relation"] == "confirms" else f"rejected {c['value']!r}"
                why = f" — {'; '.join(o['reasons'])}" if o["reasons"] else ""
                lines.append(f"    {tag}: {cite(c)}{why}")
                shown.append(c["source_id"])
            for c in r.get("pending", []):
                lines.append(f"    takes effect after {date}: {c['value']!r} {cite(c)}")
                shown.append(c["source_id"])
        if statements:
            lines.append("Other statements: " + "; ".join(statements[:15]))
        return lines, list(dict.fromkeys(shown))

    def _resolution_block(self, trace: Trace, tool: str, event_id: str,
                          subject_words: tuple[str, ...] = ()) -> tuple[str, list[str]]:
        """The resolved evidence that travels with an event's results: the facts its
        sources dispute (or that no record establishes), each with the accepted
        value and why every other source differs. The model sees the resolution
        whenever it looks at the event, not only when it asks for evidence."""
        from agentic.ingest.evidence import resolve
        try:
            ev, claims = self._event_claims(trace, tool, event_id)
        except Exception as exc:  # recorded in the trace; the result it accompanies still stands
            return f"(resolved evidence for [{event_id}] unavailable: {type(exc).__name__})", []
        if not claims:
            return "", []
        lines, cited = self._resolution_lines(resolve(claims), disputed_only=True, quotes=False,
                                              subject_words=subject_words)
        if not lines:
            return "", []
        about = f" about {' '.join(subject_words)}" if subject_words else ""
        head = (f"Resolved evidence for [{event_id}] {_short_title(ev.get('title', ''))}{about}: the facts its "
                f"sources dispute or no record establishes, resolved by source authority (decision/final record > "
                f"official record > media > provisional > unofficial) and time; base the answer on the accepted "
                f"value and say why the others differ:")
        return "\n".join([head] + lines), cited

    def t_evidence(self, trace: Trace, event_id=None, sport=None, year=None, event=None, attribute=None,
                   as_of=None) -> ToolOutput:
        """Every claim about one event's facts, resolved by source authority and time.

        Reads the event's Claim vertices from TigerGraph and resolves them with the
        rules that built its SUPERSEDES / REPEATS / CONFIRMS edges
        (agentic/ingest/evidence.py); with `as_of`, with only what was published and
        in effect by then.
        """
        from agentic.ingest.claims import ATTRIBUTES
        from agentic.ingest.evidence import resolve

        if not event_id:
            found = self._resolve_events(trace, "evidence", sport, None, year or 2028, event)
            if not found:
                return ToolOutput(f"no event matches event={event!r} sport={sport!r} year={year!r}", status="empty")
            if len(found) > 1:
                return ToolOutput("several events match; pass one event_id: " + "; ".join(
                    f"[{e['id']}] {e.get('title')}" for e in found[:10]), status="empty")
            event_id = found[0]["id"]
        ev, claims = self._event_claims(trace, "evidence", event_id)
        if not claims:
            return ToolOutput(f"no claims recorded for [{event_id}]: no source record is linked to this event",
                              status="empty")
        attr = (attribute or "").strip().lower().replace(" ", "_")
        note = ""
        if attr and attr not in ATTRIBUTES:
            note = (f" Attribute {attribute!r} is not one of {', '.join(a for a in ATTRIBUTES if a != 'other')}; "
                    f"every fact is shown.")
            attr = ""
        date = parse_date(as_of)
        if date.startswith("-"):  # a day without a year: the event's year
            date = f"{str(year or 2028)}{date}"
        resolved = resolve(claims, as_of=date)  # every attribute, so other populations are still compared
        if attr:
            kept = [r for r in resolved if r["attribute"] == attr]
            if not kept:
                have = ", ".join(sorted({r["attribute"] for r in resolved}))
                return ToolOutput(f"no {attr} claim about [{event_id}] {ev.get('title', '')}; its claims are "
                                  f"about: {have}", status="empty")
            resolved = kept
        n_src = len({c["source_id"] for c in claims})
        lines = [f"Evidence for [{event_id}] {ev.get('title', '')}: {len(claims)} claims from {n_src} sources"
                 + (f", as of {date} (later publications left out)" if date else "")
                 + ". Authority: decision/final record > official record > media > provisional > unofficial; "
                   "among equals the later effective time wins. Facts with disagreement first." + note]
        body, shown = self._resolution_lines(resolved, date=date)
        return ToolOutput("\n".join(lines + body), shown)

    # ── films and people ─────────────────────────────────────────────────────
    def t_find_films(self, trace: Trace, title=None, person=None, role="director", year_from=None,
                     year_to=None, sort_by="year") -> ToolOutput:
        y0, y1 = self._years(None, year_from, year_to)
        params = {"title_words": query_words(title, frozenset({"the", "a", "an", "film"})),
                  "person_words": query_words(person, frozenset()),
                  "role": "actor" if str(role).lower().startswith(("act", "star")) else "director",
                  "year_from": y0, "year_to": y1, "lim": 60}
        if not params["title_words"] and not params["person_words"]:
            raise ToolError("give a title or a person")
        call = trace.tg_query("find_films", "find_films", params)
        films = _rows(call.result, "films")
        if not films:
            return ToolOutput(f"no film article matches {params}", status="empty")
        key = (sort_by or "year").lower()

        def sort_key(f):
            if key.startswith("ratio"):
                return -(f.get("ratio_low") or 0)
            if key in ("gross", "budget"):
                return -(f.get(f"{key}_low") or 0)
            return f.get("year") or 0
        films.sort(key=sort_key)
        lines = [f"{len(films)} film article(s); sorted by {key}"]
        for f in films:
            ratio = "gross/budget not computable (missing figure or different currencies)"
            lo, hi = f.get("ratio_low") or 0, f.get("ratio_high") or 0
            if lo > 0:
                ratio = (f"gross/budget = {lo:.2f}" if abs(hi - lo) < 0.005 else
                         f"gross/budget = {lo:.2f} to {hi:.2f} (a figure is a range)")
            directors = ", ".join(sorted(f.get("directors") or [])) or "?"
            lines.append(f"[{f['id']}] {f.get('title')} (released {f.get('released') or 'not stated'}; "
                         f"dir. {directors}) | budget {f.get('budget') or 'not stated'} | "
                         f"gross {f.get('gross') or 'not stated'} | {ratio}")
        return ToolOutput("\n".join(lines), [f["id"] for f in films])

    def t_person_info(self, trace: Trace, name=None) -> ToolOutput:
        name_words = query_words(name, frozenset())
        if not name_words:
            raise ToolError("name is required")
        call = trace.tg_query("person_info", "person_info", {"name_words": name_words})
        persons = _rows(call.result, "persons")
        if not persons:
            return ToolOutput(f"no person named {' '.join(name_words)!r} in the graph", status="empty")
        lines, cited = [], []
        for p in persons:
            doc = p.get("doc_id")
            head = f"{p.get('name')}" + (f" [{doc}] has an article" if _present(doc) else " (no article of their own)")
            lines.append(head)
            if p.get("directed"):
                lines.append("  directed: " + "; ".join(_tag_films(p["directed"])))
                cited += [x.split(" = ")[0] for x in p["directed"]]
            if p.get("starred"):
                lines.append("  starred in: " + "; ".join(_tag_films(p["starred"])))
            if p.get("terms"):
                lines.append(f"  office terms in graph: {p['terms']} (use office_terms)")
            if _present(p.get("infobox")):
                lines.append("  infobox: " + str(p["infobox"])[:1500].replace("\n", " ; "))
            if _present(doc):
                cited.append(doc)
        return ToolOutput("\n".join(lines), cited)

    def t_office_terms(self, trace: Trace, name=None, office=None) -> ToolOutput:
        name_words = query_words(name, frozenset())
        if not name_words:
            raise ToolError("name is required")
        office_words = [w for w in query_words(office, frozenset({"the", "of", "a", "an"}))
                        if not re.fullmatch(r"\d+(st|nd|rd|th)", w)]
        call = trace.tg_query("office_terms", "office_terms",
                              {"name_words": name_words, "office_words": office_words})
        terms = _rows(call.result, "terms")
        neighbours = _rows(call.result, "neighbour_terms")
        if not terms:
            persons = _rows(call.result, "persons")
            who = ", ".join(p.get("name", "") for p in persons) or "nobody"
            return ToolOutput(f"no office terms for {' '.join(name_words)!r}"
                              + (f" matching office {' '.join(office_words)!r}" if office_words else "")
                              + f" (persons matched: {who})", status="empty")
        lines = ["Terms of the person asked about:"]
        cited = []
        for t in sorted(terms, key=lambda t: (t.get("holder", ""), t.get("start_iso") or "")):
            lines.append("  " + _term_line(t))
            cited.append(t["doc_id"])
        if neighbours:
            lines.append("Same office, held by their predecessors/successors (from those people's articles):")
            for t in sorted(neighbours, key=lambda t: (t.get("holder", ""), t.get("start_iso") or "")):
                lines.append("  " + _term_line(t))
                cited.append(t["doc_id"])
        totals = _val(call.result, "total_days", {}) or {}
        counts = _val(call.result, "term_count", {}) or {}
        if totals:
            lines.append("Total time per holder and office (summed in the database):")
            for k in sorted(totals):
                days = totals[k]
                lines.append(f"  {k}: {counts.get(k, '?')} term(s), {days} days ≈ {days / 365.2425:.2f} years")
        return ToolOutput("\n".join(lines), list(dict.fromkeys(cited)))


_STOP = frozenset({"why", "how", "what", "who", "when", "was", "were", "is", "are", "did", "does",
                   "do", "and", "or", "to", "for", "on", "with", "after", "before", "by", "from",
                   "his", "her", "their", "its", "it", "this", "that", "as", "be", "been", "according",
                   "corpus", "happened", "explain"})


def _join_chunks(texts: list[str]) -> str:
    """Rejoin overlapping chunks: drop the start of each chunk that repeats the previous tail."""
    if not texts:
        return ""
    out = texts[0]
    for t in texts[1:]:
        cut = 0
        for size in range(min(len(t), 600), 20, -1):
            if out.endswith(t[:size]):
                cut = size
                break
        out += t[cut:]
    return out


def _window_score(text: str, terms: list[str], size: int = 500) -> tuple[int, int, int]:
    """(distinct search words, in prose?, start) of the best window in a text.

    Ties go to prose over the infobox: a name appears in both, and the reason
    or the context a question asks about is in the prose.
    """
    folded = fold(text)
    hits = sorted((m.start(), t) for t in terms for m in re.finditer(re.escape(t), folded))
    if not hits:
        return (0, 0, 0)
    box_end = folded.find("\n\n") if folded.startswith("[infobox") else -1
    best = (0, 0, 0)
    for start, _ in hits:
        inside = {t for pos, t in hits if start - size // 3 <= pos < start + 2 * size // 3}
        best = max(best, (len(inside), int(start > box_end), start))
    return best


# A search whose every word is in at most this many documents lists all of them.
FULL_MATCHES_SHOWN = 10


def _best_window(text: str, terms: list[str], size: int = 500) -> str:
    """The stretch of text where the most distinct search words occur together."""
    _, _, start = _window_score(text, terms, size)
    lo = max(0, start - size // 3)
    return text[lo: lo + size].replace("\n", " ")


def _snippet(text: str, term: str, before: int = 220, after: int = 380) -> str:
    i = fold(text).find(term)
    i = max(i, 0)
    return text[max(0, i - before): i + after].replace("\n", " ")


def _tag_films(items) -> list[str]:
    out = []
    for x in sorted(items, key=lambda s: s.split(" = ", 1)[-1]):
        doc, _, rest = x.partition(" = ")
        out.append(f"{rest.replace('(-1)', '(year not stated)')} [{doc}]")
    return out


def _term_line(t: dict) -> str:
    office = t.get("office") or "office not named"
    if not t.get("office_stated"):
        office += " (office inferred: the infobox block continues the office named above it)"
    span = f"{t.get('term_start') or '?'} – {t.get('term_end') or 'no end date stated'}"
    if _present(t.get("duration")):
        span += f" ({t['duration']})"
    return (f"[{t.get('doc_id')}] {t.get('holder')} — {office} | {span} | predecessor: "
            f"{t.get('predecessor') or 'not stated'} | successor: {t.get('successor') or 'not stated'}")


TOOL_NAMES = sorted(n[2:] for n in dir(Tools) if n.startswith("t_"))

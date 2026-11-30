"""Ingestion rules: the behaviours lookups and answers depend on.

No TigerGraph and no LLM: these run in well under a second.
"""
from __future__ import annotations

from datetime import date

from agentic.ingest.build_graph import (
    Graph,
    add_event,
    add_officeholder,
    add_source,
    event_genders,
    link_sources,
)
from agentic.ingest.parse import (
    describe_duration,
    first_sentence,
    infobox_blocks,
    medal_cells,
    parse_date,
    parse_money,
    parse_results_table,
    parse_source_record,
    split_names,
    stated_gender,
)
from agentic.text import fold, query_words, word_key, words


# ── text normalisation ─────────────────────────────────────────────────────
def test_fold_handles_letters_nfkd_leaves_alone():
    assert fold("Ole Einar Bjørndalen") == "ole einar bjorndalen"
    assert fold("Áron Szilágyi") == "aron szilagyi"


def test_event_words_unify_units_and_possessives():
    assert words("Women's 50-metre freestyle") == words("Women's 50 metres freestyle")
    assert words("Men's 10,000 metres") == ("men", "10000", "metre")
    assert words("Women's 10 m air pistol") == words("Women's 10 metre air pistol")
    assert words("Men's +100kg") == ("men", "+100", "kg")
    assert words("Men's 63.5 kg") == ("men", "63.5", "kg")


def test_word_key_is_whole_word():
    key = word_key("Women's sabre")
    assert " women " in key and " men " not in key


def test_query_words_drop_filler_and_years():
    assert query_words("the men's 80 kg event at the 2024 Olympics") == ["men", "80", "kg"]


# ── infoboxes ──────────────────────────────────────────────────────────────
FILM = """[Infobox film]
  name: Jab We Met
  budget: 15 crore
[Infobox album]
  name: Jab We Met
  type: Soundtrack

Prose."""


def test_every_infobox_block_is_parsed():
    blocks = infobox_blocks(FILM)
    assert [k for k, _ in blocks] == ["film", "album"]
    assert blocks[0][1]["budget"] == "15 crore"


def test_medal_cells_read_both_second_bronze_spellings():
    a = medal_cells({"bronze": "A", "bronzeNOC": "FRA", "bronze2": "B", "bronzeNOC2": "JPN"})
    b = medal_cells({"bronze": "A", "bronzeNOC": "FRA", "bronze2": "B", "bronze2NOC": "JPN"})
    assert a == b == [("bronze", "A", "FRA"), ("bronze", "B", "JPN")]


def test_split_names_on_case_joins_but_not_prefixes():
    assert split_names("Rudolf DombiRoland Kökény") == ["Rudolf Dombi", "Roland Kökény"]
    assert split_names("Ian MacLennan") == ["Ian MacLennan"]


def test_money_ranges_scales_and_currency():
    assert parse_money("$65–70million") == {"low": 65e6, "high": 70e6, "currency": "USD"}
    assert parse_money("$1.058 billion")["low"] == 1.058e9
    assert parse_money("15 crore")["currency"] == "INR"
    assert parse_money("$482.3millionThis is the cumulative gross")["low"] == 482.3e6


def test_dates_and_durations():
    assert parse_date("January 5, 1995") == (date(1995, 1, 5), "day")
    assert parse_date("19 April 1978") == (date(1978, 4, 19), "day")
    assert parse_date("January 1983") == (date(1983, 1, 1), "month")
    assert describe_duration(date(1978, 4, 19), date(1978, 5, 15)) == (26, "26 days")
    assert describe_duration(date(1995, 1, 5), date(2003, 1, 8))[1] == "8 years and 3 days"


def test_results_table_keeps_disqualified_rows():
    text = "x\n\nResults table\nRank | Athlete | Nation | Mark\n1 | A B | FIN | 14.92 m\nDSQ | C D | CZE | 15.19 m\n"
    rows = parse_results_table(text)
    assert rows[-1] == {"rank": "DSQ", "athlete": "C D", "noc": "CZE", "mark": "15.19 m"}


def test_source_record_header_to_utc():
    text = ("[Synthetic document: ...]\n\nSource: LA28 jury (signed result)\n"
            "Published: 2028-07-23 22:15 PDT (UTC−07:00)\n\nBody text.")
    meta = parse_source_record(text)
    assert meta["published_utc"] == "2028-07-24T05:15Z"
    assert meta["signed"] is True and meta["body"] == "Body text."


# ── graph construction ─────────────────────────────────────────────────────
def _event(doc_id, sport, year, event, gold, noc, extra=""):
    return {"doc_id": doc_id, "title": f"{sport} at the {year} Summer Olympics – {event}",
            "text": f"[Infobox Olympic event]\n  event: {event}\n  games: {year} Summer\n"
                    f"  gold: {gold}\n  goldNOC: {noc}\n  nations: 20\n{extra}\nProse."}


def test_same_event_across_years_shares_one_series():
    g, by_games = Graph(), {}
    from collections import defaultdict
    by_games = defaultdict(dict)
    add_event(g, _event("Q1", "Judo", 2012, "Men's +100 kg", "Teddy Riner", "FRA"), by_games)
    add_event(g, _event("Q2", "Judo", 2016, "Men's +100kg", "Teddy Riner", "FRA"), by_games)
    series = {v["series_id"] for (t, _), v in g.vertices.items() if t == "Event"}
    assert len(series) == 1


def _article(doc_id, sport, year, event, infobox_event, lead):
    return {"doc_id": doc_id, "title": f"{sport} at the {year} Summer Olympics – {event}",
            "text": f"[Infobox Olympic event]\n  event: {infobox_event}\n  games: {year} Summer\n"
                    f"  gold: A {doc_id}\n  goldNOC: AAA\n  nations: 20\n\n{lead} Second sentence."}


def test_the_gender_an_event_article_states_for_itself():
    assert stated_gender("Men's 60 kg") == "men"
    assert stated_gender("Light flyweight", "Light flyweight boxing",
                         "The men's light flyweight event was part of the boxing programme.") == "men"
    assert stated_gender("Individual", "Men's biathlon individual", "") == "men"
    assert stated_gender("470", "470", "The Mixed 470 was a sailing event.") == "mixed"
    # A gender word that does not name the event is not its gender; nothing is guessed.
    assert stated_gender("Individual dressage", "Individual dressage",
                         "The individual dressage was open to both men and women.") == ""
    assert stated_gender("Doubles", "Doubles", "The doubles luge took place on 15 February.") == ""
    assert first_sentence("The men's event was held in Seoul. 34 boxers competed.") == \
        "The men's event was held in Seoul."
    assert first_sentence("Boxers up to 48.5 kg took part. It ran a week.") == "Boxers up to 48.5 kg took part."


def test_an_ungendered_title_joins_its_gendered_series_only_when_its_articles_agree():
    from collections import defaultdict
    docs = [
        _article("B88", "Boxing", 1988, "Light flyweight", "Light flyweight boxing", "The men's light flyweight event ran."),
        _article("B96", "Boxing", 1996, "Light flyweight", "Light flyweight boxing", "The light flyweight class ran."),
        _article("B12", "Boxing", 2012, "Men's light flyweight", "Men's light flyweight", "It ran."),
        # Articles that disagree describe different events: left as they are.
        _article("S88", "Sailing", 1988, "Finn", "Finn", "The Mixed Finn was a sailing event."),
        _article("S96", "Sailing", 1996, "Finn", "Finn", "The men's Finn was a sailing event."),
        # No article states a gender: nothing is guessed.
        _article("L02", "Luge", 2002, "Doubles", "Doubles", "The doubles luge took place."),
    ]
    genders = event_genders(docs)
    assert genders == {"B88": "men", "B96": "men"}
    g, by_games = Graph(), defaultdict(dict)
    for d in docs:
        add_event(g, d, by_games, genders.get(d["doc_id"], ""))
    ev = {vid: v for (t, vid), v in g.vertices.items() if t == "Event"}
    assert ev["B88"]["series_id"] == ev["B96"]["series_id"] == ev["B12"]["series_id"] == "boxing|summer|men light flyweight"
    assert ev["B88"]["event_name"] == "Light flyweight"            # as titled; source linking reads this
    assert " men " in ev["B96"]["words"]                            # "men's light flyweight" now finds 1996
    assert ev["S88"]["series_id"] == ev["S96"]["series_id"] == "sailing|summer|finn"
    assert ev["L02"]["series_id"] == "luge|summer|doubles"
    assert g.vertices[("EventSeries", "boxing|summer|men light flyweight")]["name"] == "Men's light flyweight"


def test_unlabelled_office_block_continues_the_office_above_it():
    doc = {"doc_id": "Q9", "title": "X Y", "text": (
        "[Infobox officeholder]\n  name: X Y\n  order: President of Z\n"
        "  term_start: 1 May 1990\n  term_end: 1 May 1991\n"
        "  constituency_MP2: Ubenide\n"
        "  term_start3: 1 May 1980\n  term_end3: 1 May 1984\n")}
    g = Graph()
    add_officeholder(g, doc)
    terms = {v["id"]: v for (t, _), v in g.vertices.items() if t == "OfficeTerm"}
    assert terms["Q9#0"]["office"] == "President of Z" and terms["Q9#0"]["office_stated"]
    assert terms["Q9#3"]["office"] == "Member of Parliament for Ubenide"
    assert not terms["Q9#3"]["office_stated"]


def test_source_links_by_whole_event_name_not_substring():
    from collections import defaultdict
    g, by_games = Graph(), defaultdict(dict)
    add_event(g, _event("E1", "Fencing", 2028, "Men's sabre", "A B", "CHN"), by_games)
    add_event(g, _event("E2", "Fencing", 2028, "Women's sabre", "C D", "KOR"), by_games)
    text = ("Source: Fencing jury (certified register)\nPublished: 2028-07-16 22:00 PDT (UTC−07:00)\n\n"
            "Women's sabre medals are final.")
    doc = {"doc_id": "S1", "title": "Register", "text": text}
    meta = parse_source_record(text)
    add_source(g, doc, meta)
    link_sources(g, [(doc, meta)], by_games)
    about = [e["to"] for e in g.edges.values() if e["type"] == "ABOUT"]
    assert about == ["E2"]

"""Phase 2 retrieval rules that need no TigerGraph: linking, chunk text, dates, display."""
import pytest

from agentic.agent.tools import ToolError, _linked_sources, parse_date
from agentic.ingest.build_graph import Graph, link_sources, written_date
from agentic.ingest.vectors import searchable_text


def _event(g, eid, sport, name, venue, **medals):
    g.vertex("Event", eid, title=f"{sport} at the 2028 Summer Olympics – {name}", sport=sport,
             event_name=name, venue=venue, year=2028, games_id="2028-Summer", **medals)


def _source(doc_id, title, publisher, body):
    return ({"doc_id": doc_id, "title": title}, {"publisher": publisher, "body": body, "pub_year": 2028})


def _about(g):
    return sorted((src, dst, row.get("via")) for (t, _s, src, _d, dst, _), row in g.edges.items() if t == "ABOUT")


def test_a_distinctive_sport_word_separates_events_sharing_name_and_venue():
    g = Graph()
    _event(g, "BAD", "Badminton", "Men's singles", "Westside Pavilion")
    _event(g, "TT", "Table tennis", "Men's singles", "Westside Pavilion")
    _event(g, "TEN", "Tennis", "Men's singles", "Tennis Center")
    link_sources(g, [_source("S1", "Westside Pavilion control desk – start log", "control desk",
                             "Men's singles, table 1, evening match: started 18:32 PDT."),
                     _source("S2", "Fan schedule blog: men's singles match pushed back", "Fan blog",
                             "the evening men's singles match on table 1 has been pushed back a day.")], {})
    assert _about(g) == [("S1", "TT", "event_name"), ("S2", "TT", "event_name")]


def test_a_generic_name_without_sport_or_venue_is_not_linked():
    g = Graph()
    _event(g, "BAD", "Badminton", "Men's singles", "Westside Pavilion")
    _event(g, "TEN", "Tennis", "Men's singles", "Tennis Center")
    link_sources(g, [_source("S1", "Results", "feed", "Men's singles: final at 18:00.")], {})
    assert _about(g) == []


def test_sport_and_a_plural_surname_link_a_record_to_that_medallists_events():
    g = Graph()
    _event(g, "M", "Archery", "Men's individual", "Field", gold="Timur Tursunov")
    _event(g, "W", "Archery", "Women's individual", "Field", bronze="Aigerim Tursunov")
    _event(g, "X", "Fencing", "Men's sabre", "Hall", gold="Ivan Tursunov")
    link_sources(g, [_source("S7", "Fan post: the Tursunov archers", "Fan account",
                             "Two Tursunovs on the archery podiums this week!")], {})
    assert _about(g) == [("S7", "M", "sport_and_surname"), ("S7", "W", "sport_and_surname")]


def test_chunk_text_drops_the_synthetic_notice_and_writes_out_the_date():
    doc = {"doc_id": "S", "title": "t", "text": "[Synthetic document: this record describes fictional LA 2028 "
           "events created for the hackathon.]\n\nSource: Range Report\nPublished: 2028-07-28 09:00 PDT "
           "(UTC−07:00)\n\n42 shooters lined up."}
    text = searchable_text(doc)
    assert "Synthetic document" not in text
    assert "28 July 2028" in text and "42 shooters" in text
    assert written_date("2028-07-01 09:00 PDT") == "1 July 2028"


def test_effective_times_are_shown_in_the_records_own_zone():
    from agentic.agent.tools import _local_time
    rec = {"published_local": "2028-07-23 22:15 PDT", "published_utc": "2028-07-24T05:15Z"}
    assert _local_time("2028-07-24T05:15Z", rec) == "22:15 PDT on 23 July 2028"
    assert _local_time("", rec) == ""
    assert _local_time("2029-02-01", rec) == "1 February 2029"  # a day with no time of day


def test_dates_are_read_as_questions_write_them():
    assert parse_date("2028-07-28") == "2028-07-28"
    assert parse_date("July 28") == "-07-28"
    assert parse_date("28 July 2028") == "2028-07-28"
    assert parse_date("Jul 2, 2028") == "2028-07-02"
    assert parse_date("") == ""
    with pytest.raises(ToolError):
        parse_date("last week")


ROWS = ["S2 | 2028-07-24 11:40 PDT | Spectator blog | unsigned | Notes | Bouchardy third.",
        "S1 | 2028-07-23 21:09 PDT | Scoreboard operator | unsigned | Capture | PROVISIONAL RESULTS."]


def test_linked_sources_in_a_list_are_named_oldest_first_and_not_citable():
    line, shown = _linked_sources(ROWS)
    assert line.index("S1") < line.index("S2") and "source_records" in line
    assert shown == [] and "PROVISIONAL" not in line
    assert _linked_sources([]) == ("", [])


def test_one_events_linked_sources_are_shown_whole_and_citable():
    text, shown = _linked_sources(ROWS + ["S3 | 2028-07-23 22:15 PDT | Jury | signed | Result | Official."],
                                  inline=True)
    assert shown == ["S1", "S3", "S2"]  # oldest first: 23 Jul 21:09, 23 Jul 22:15, 24 Jul
    assert "PROVISIONAL RESULTS." in text and "signed/certified/binding: yes" in text
    # an athlete's rows carry the athlete's name first
    _, shown = _linked_sources(["Ann Lee | S9 | 2028-07-20 10:00 PDT | Jury | signed | Decision | Text"], inline=True)
    assert shown == ["S9"]

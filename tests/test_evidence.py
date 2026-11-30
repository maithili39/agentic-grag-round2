"""The claims layer: source authority, grounding, and resolution of disagreeing claims.

Fixtures are invented, not corpus records, so the rules are tested as rules.
"""
from agentic.ingest.authority import (
    DECISION,
    OFFICIAL,
    PROVISIONAL,
    UNOFFICIAL,
    claim_tier,
    source_authority,
)
from agentic.ingest.claims import (
    article_claims,
    event_end,
    grounded,
    quote_in_record,
    source_claims,
)
from agentic.ingest.evidence import NOT_ESTABLISHED, norm_value, relation_edges, resolve


def test_source_types_set_the_tier():
    assert source_authority("Regional judo jury (signed decision)").tier == DECISION
    assert source_authority("Hockey federation (registration system)").tier == OFFICIAL
    assert source_authority("Arena display operator", "Board capture", "Header read PROVISIONAL RESULTS.").tier \
        == PROVISIONAL
    assert source_authority("Planning office", "Draft allocation v0.3", "Subject to change.").tier == PROVISIONAL
    assert source_authority("Swim fan blog").tier == UNOFFICIAL
    assert source_authority("City ticketing (automated email)").tier == UNOFFICIAL
    # a decision that mentions a provisional item is still a decision
    assert source_authority("Diving jury (signed result)", "", "The preliminary order was wrong.").tier == DECISION
    assert claim_tier(DECISION, "projected") == UNOFFICIAL and claim_tier(OFFICIAL, "") == OFFICIAL


def C(i, src, tier, value, published, attribute="result_place", subject="Ana Ruiz", effective="", event="E1"):
    return {"id": i, "event_id": event, "attribute": attribute, "subject": subject, "value": value,
            "tier": tier, "source_id": src, "published_utc": published, "published_local": published,
            "effective_utc": effective}


def _by_id(r):
    return {o["claim"]["id"]: o for o in r["others"]}


def test_a_signed_decision_beats_a_provisional_board_and_a_later_blog_that_copies_it():
    claims = [C("board", "S1", PROVISIONAL, "3", "2030-05-01T20:00Z"),
              C("jury", "S2", DECISION, "4", "2030-05-01T21:00Z", effective="2030-05-01T21:00Z"),
              C("blog", "S3", UNOFFICIAL, "3", "2030-05-02T09:00Z")]
    (r,) = resolve(claims)
    assert r["accepted"]["id"] == "jury" and r["status"] == "established"
    blog = " ".join(_by_id(r)["blog"]["reasons"])
    assert "lower authority" in blog and "published after S2" in blog and "repeats the value of S1" in blog
    edges = relation_edges([r])
    assert ("REPEATS", "blog", "board", "same value, published later") in edges
    assert any(e[0] == "SUPERSEDES" and e[1:3] == ("jury", "blog") for e in edges)


def test_an_official_not_established_outranks_unofficial_figures():
    claims = [C("o", "S1", OFFICIAL, "not established", "2030-05-03T10:00Z", "incident_duration", "pause"),
              C("w1", "S2", UNOFFICIAL, "11", "2030-05-01T10:00Z", "incident_duration", "pause"),
              C("w2", "S3", UNOFFICIAL, "approx. 14", "2030-05-01T11:00Z", "incident_duration", "pause")]
    (r,) = resolve(claims)
    assert r["status"] == "not established"
    assert all("not established by any record of higher authority" in " ".join(o["reasons"]) for o in r["others"])


def test_as_of_resolves_with_what_was_published_and_in_effect_then():
    claims = [C("draft", "S1", PROVISIONAL, "North Arena", "2030-03-01T10:00Z", "venue", ""),
              C("final", "S2", DECISION, "South Velodrome", "2030-04-01T10:00Z", "venue", ""),
              C("site", "S3", UNOFFICIAL, "North Arena", "2030-05-20T10:00Z", "venue", "")]
    assert resolve(claims, as_of="2030-03-15")[0]["accepted"]["id"] == "draft"
    (r,) = resolve(claims, as_of="2030-04-02")
    assert r["accepted"]["id"] == "final" and "site" not in _by_id(r)
    (r,) = resolve(claims)
    assert "repeats the value of S1" in " ".join(_by_id(r)["site"]["reasons"])


def test_a_change_that_takes_effect_later_is_pending_before_then():
    claims = [C("entry", "S1", DECISION, "AAA", "2030-01-01T10:00Z", "nationality", "Kim Ode"),
              C("transfer", "S2", DECISION, "BBB", "2030-06-01T10:00Z", "nationality", "Kim Ode",
                effective="2030-07-01T00:00Z")]
    (r,) = resolve(claims, as_of="2030-06-15")
    assert r["accepted"]["id"] == "entry" and [c["id"] for c in r["pending"]] == ["transfer"]
    assert resolve(claims, as_of="2030-07-02")[0]["accepted"]["id"] == "transfer"


def test_an_effective_day_with_no_time_stays_a_day():
    # "effective 1 July 2030" once became "2030", the number: in effect all year.
    assert norm_value("2030-07-01") == "2030-07-01"
    claims = [C("entry", "S1", DECISION, "AAA", "2030-01-01T10:00Z", "nationality", "Kim Ode"),
              C("transfer", "S2", DECISION, "BBB", "2030-06-01T10:00Z", "nationality", "Kim Ode",
                effective=norm_value("2030-07-01"))]
    (r,) = resolve(claims, as_of="2030-06-15")
    assert r["accepted"]["id"] == "entry" and [c["id"] for c in r["pending"]] == ["transfer"]
    assert resolve(claims, as_of="2030-07-01")[0]["accepted"]["id"] == "transfer"


def test_resolution_shown_with_results_keeps_disputed_facts_and_the_persons_own():
    from agentic.agent.tools import Tools
    claims = [C("board", "S1", PROVISIONAL, "3", "2030-05-01T20:00Z", subject="Ana Ruiz"),
              C("jury", "S2", DECISION, "4", "2030-05-01T21:00Z", subject="Ana Ruiz"),
              C("venue", "E1", DECISION, "Hall A", "", "venue", ""),
              C("ne", "S3", OFFICIAL, "not established", "2030-05-02T10:00Z", "incident_duration", "pause"),
              C("eve", "S4", UNOFFICIAL, "11", "2030-05-02T09:00Z", "incident_duration", "pause")]
    resolved = resolve(claims)
    lines, cited = Tools._resolution_lines(resolved, disputed_only=True, quotes=False)
    text = "\n".join(lines)
    assert "result_place · Ana Ruiz: = 4" in text and "rejected '3'" in text
    assert "NOT ESTABLISHED" in text and "venue" not in text      # an undisputed fact is left out
    mine, _ = Tools._resolution_lines(resolved, disputed_only=True, subject_words=("ana", "ruiz"))
    assert all("Ana Ruiz" in x or x.startswith("    ") for x in mine) and "pause" not in "\n".join(mine)
    assert {"S1", "S2", "S3", "S4"} <= set(cited)


class _ClaimsTG:
    """Answers event_claims for one event with a venue and an incident duration."""
    context: dict = {}

    def query(self, name, params):
        from agentic.tg.client import QueryCall
        rows = [{"v_id": c["id"], "attributes": {k: v for k, v in c.items() if k != "id"}} for c in [
            C("v1", "E1", DECISION, "Hall A", "", "venue", ""),
            C("d1", "S5", OFFICIAL, "not established", "2030-05-02T10:00Z", "incident_duration", "pause"),
            C("d2", "S6", UNOFFICIAL, "14", "2030-05-02T09:00Z", "incident_duration", "pause")]]
        return QueryCall(name, params, [{"event": [{"v_id": "E1", "attributes": {"title": "Event One"}}]},
                                        {"claims": rows}], len(rows), 1.0, "t")


def test_evidence_tool_shows_every_fact_for_an_unknown_attribute_and_names_the_real_ones():
    from agentic.agent.tools import Tools
    from agentic.agent.trace import Trace
    tools = Tools(_ClaimsTG())
    out = tools.t_evidence(Trace(tools.tg, "q", "r"), event_id="E1", attribute="equipment stoppage")
    assert "is not one of" in out.text and "NOT ESTABLISHED" in out.text and out.status == "ok"
    missing = tools.t_evidence(Trace(tools.tg, "q", "r"), event_id="E1", attribute="nations")
    assert missing.status == "empty" and "its claims are about: incident_duration, venue" in missing.text
    assert "no source record is linked" not in missing.text


def test_the_same_instant_in_two_time_zones_agrees():
    assert norm_value("2030-07-15T18:30-07:00") == norm_value("2030-07-16T01:30Z") == "2030-07-16T01:30Z"
    claims = [C("venue", "S1", OFFICIAL, "2030-07-15T18:30-07:00", "2030-07-15T16:00Z", "scheduled_start", ""),
              C("feed", "S2", 3, "2030-07-16T01:30Z", "2030-07-15T16:10Z", "scheduled_start", "")]
    (r,) = resolve(claims)
    assert _by_id(r)["feed"]["relation"] == "confirms"


def test_a_number_from_another_population_is_named():
    claims = [C("cert", "S1", DECISION, "40", "2030-05-01T19:00Z", "competitors", ""),
              C("news", "S2", UNOFFICIAL, "42", "2030-05-02T09:00Z", "competitors", ""),
              C("reg", "S3", OFFICIAL, "42", "2030-04-20T17:00Z", "registered_entries", "")]
    news = next(r for r in resolve(claims) if r["attribute"] == "competitors")
    assert "other population: 42 is the registered entries in S3" in " ".join(_by_id(news)["news"]["reasons"])


def test_a_fact_only_unofficial_sources_state_is_unconfirmed():
    (r,) = resolve([C("fan", "S1", UNOFFICIAL, "cousins", "2030-05-01T10:00Z", "relationship", "A and B")])
    assert r["status"] == "unconfirmed"


def test_a_stated_replacement_rejects_the_replaced_value():
    claims = [C("plan", "S1", OFFICIAL, "2030-07-29T19:00-07:00", "2030-07-26T17:00Z", "scheduled_start", ""),
              {**C("move", "S2", DECISION, "2030-07-30T09:00-07:00", "2030-07-28T23:00Z", "scheduled_start", ""),
               "replaces": "2030-07-29T19:00-07:00"},
              C("mail", "S3", UNOFFICIAL, "2030-07-29T19:00-07:00", "2030-07-29T15:00Z", "scheduled_start", "")]
    (r,) = resolve(claims)
    assert r["accepted"]["id"] == "move"
    assert "replaced by S2" in " ".join(_by_id(r)["plan"]["reasons"])
    assert "replaced by S2" not in " ".join(_by_id(r)["mail"]["reasons"])  # published after the change
    assert "repeats the value of S1" in " ".join(_by_id(r)["mail"]["reasons"])


def test_event_level_facts_ignore_how_records_name_the_subject():
    claims = [C("a", "S1", OFFICIAL, "not established", "2030-05-03T10:00Z", "incident_duration", "pause"),
              C("b", "S2", UNOFFICIAL, "11", "2030-05-01T10:00Z", "incident_duration", "hold-up")]
    assert len(resolve(claims)) == 1


def test_free_statements_never_conflict_and_person_facts_cross_events():
    claims = [C("x", "S1", DECISION, "official", "2030-05-01T10:00Z", "other", ""),
              C("y", "S1", DECISION, "takes effect at 22:15", "2030-05-01T10:00Z", "other", "")]
    assert all(not r["others"] for r in resolve(claims))
    claims = [C("p", "S1", DECISION, "AAA", "2030-01-01T10:00Z", "nationality", "Kim Ode", event="E1"),
              C("q", "S2", UNOFFICIAL, "BBB", "2030-02-01T10:00Z", "nationality", "Kim Ode", event="E2")]
    (r,) = resolve(claims)
    assert r["accepted"]["id"] == "p" and _by_id(r)["q"]["relation"] == "rejected"


def test_values_normalise():
    assert norm_value("approx. 14 min") == "14"
    assert norm_value("no data (sensor packet missing)") == NOT_ESTABLISHED
    assert norm_value("Carson  Velodrome") == "carson velodrome"


def test_a_claim_must_quote_the_record_and_its_number_must_be_in_the_quote():
    text = "Registered entries as of 20 May: 42 entry slots. Two slots are reserves."
    assert grounded({"attribute": "registered_entries", "value": "42", "quote": "42 entry slots"}, text) == ""
    assert "not in the record" in grounded({"attribute": "registered_entries", "value": "42",
                                            "quote": "42 athletes entered"}, text)
    assert "number 40" in grounded({"attribute": "registered_entries", "value": "40", "quote": "42 entry slots"}, text)
    assert grounded({"attribute": "other", "value": "2 reserves", "quote": "Two slots are reserves"}, text) == ""
    assert grounded({"attribute": "medal_count", "value": "2", "quote": "Two slots are reserves"}, text) == ""
    both = "Both bronze medals are final."
    assert grounded({"attribute": "medal_count", "value": "2", "quote": both}, both) == ""
    assert grounded({"attribute": "scheduled_start", "value": "2030-05-20T18:30-07:00",
                     "quote": "Registered entries as of 20 May"}, text).startswith("time 18:30")


def test_one_item_of_a_list_can_be_quoted_without_the_items_before_it():
    board = "Board at 21:07. Displayed order: 1 Ana Lind, 2 Bo Kerr, 3 Cy Moss. Header read PROVISIONAL."
    assert quote_in_record("Displayed order: 3 Cy Moss", board)
    assert quote_in_record("Displayed order: 2 Bo Kerr", board)
    assert grounded({"attribute": "result_place", "value": "3", "quote": "Displayed order: 3 Cy Moss"}, board) == ""
    # Pieces must follow the record's order, be substantial, and lie close together.
    assert not quote_in_record("3 Cy Moss. Displayed order:", board)
    assert not quote_in_record("Displayed order: 4 Di Park", board)
    far = "Displayed order: 1 Ana Lind. " + "Filler words. " * 40 + "Cy Moss withdrew."
    assert not quote_in_record("Displayed order: Cy Moss withdrew.", far)
    # The value check still runs on the quote: a number it does not contain fails.
    assert "number 9" in grounded({"attribute": "competitors", "value": "9",
                                   "quote": "Displayed order: 3 Cy Moss"}, board)


def test_a_person_fact_stated_without_an_event_belongs_to_the_records_events():
    doc = {"doc_id": "R1", "title": "Register extract", "text": ""}
    meta = {"publisher": "Delegation register", "published_local": "2030-05-01 12:00 PDT",
            "published_utc": "2030-05-01T19:00Z", "body": "Relationship between A and B: not recorded here."}
    events = [{"id": "E2", "title": "Women's x"}, {"id": "E1", "title": "Men's x"}]
    raw = [{"event_id": "", "attribute": "relationship", "subject": "A and B", "value": "not established",
            "quote": "Relationship between A and B: not recorded here."},
           {"event_id": "", "attribute": "venue", "subject": "", "value": "Hall A",
            "quote": "Relationship between A and B"}]
    rows, problems = source_claims(doc, meta, events, raw)
    # The person fact is kept; an event fact with no event is still refused.
    assert [(r["attribute"], r["event_id"]) for r in rows] == [("relationship", "E1")]
    assert len(problems) == 1 and "not one of its linked events" in problems[0]


def test_the_event_article_gives_final_record_claims():
    e = {"id": "E9", "venue": "Hall A", "competitors": 33, "nations": 18, "gold": "A", "silver": "B",
         "bronze": "C", "bronze2": "D", "date_raw": "15–16 July 2030"}
    claims = article_claims(e)
    got = {(c["attribute"], c["subject"], c["value"]) for c in claims}
    assert {("venue", "", "Hall A"), ("competitors", "", "33"), ("result_place", "D", "3"),
            ("medal_count", "bronze", "2")} <= got
    assert all(c["tier"] == DECISION and c["effective_utc"] == "2030-07-16T23:59Z" for c in claims)
    assert event_end("16 July 2030") == "2030-07-16T23:59Z" and event_end("") == ""

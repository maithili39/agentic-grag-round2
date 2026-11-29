"""The grader's deterministic rules (no LLM, no network)."""
import json

from agentic.eval.grade import Nations, compare, grade, schema_of, tokens, value_match

NATIONS = Nations({"JPN": {("japan",)}, "RSA": {("south", "africa")}, "NED": {("netherlands",)}})


class FakeLLM:
    """Returns a fixed reply per prompt kind, so the code paths can be tested."""

    def __init__(self, parsed=None, verdicts=None):
        self.parsed, self.verdicts = parsed, verdicts

    def complete(self, messages, **_):
        prompt = messages[0]["content"]
        reply = {"parsed": self.parsed} if prompt.startswith("Extract") else {"verdicts": self.verdicts}

        class C:
            input_tokens = output_tokens = 1

            def json(self):
                return reply
        return C()


class NoCache:
    tokens = 0

    def ask(self, llm, prompt):
        return llm.complete([{"role": "user", "content": prompt}]).json()


def test_tokens_unify_dashes_units_numbers_and_accents():
    assert tokens("Women’s artistic individual all‑around") == tokens("Women's artistic individual all-around")
    assert tokens("Men's 100 m") == tokens("Men's 100 metres")
    assert tokens("eight gold medals")[0] == "8"
    assert tokens("Ban Hyo‑jin") == ("ban", "hyo", "jin")
    assert tokens("Aurélien Bouchardy") == ("aurelien", "bouchardy")
    assert "22:15" in tokens("at 22:15 PDT")


def test_value_match_rules():
    assert value_match("JPN", "Japan", NATIONS) and value_match("JPN", "JPN", NATIONS)
    assert value_match("RSA", "Sipho Asante-Mensah of South Africa", NATIONS)
    assert not value_match("JPN", "China", NATIONS)
    assert value_match(8, "eight", NATIONS) and not value_match(8, "9", NATIONS)
    assert value_match("Women's floor", "women's floor exercise", NATIONS)
    assert not value_match("Teddy Riner", "Riner", NATIONS)          # a name is never cut to one word
    assert value_match("Men's 100 metres", "100 metres", NATIONS)    # one word of a long name may drop


def test_list_items_are_matched_one_to_one_with_partial_credit_and_extras():
    ref = [{"year": 2012, "event": "Men's +100 kg", "medal": "gold"},
           {"year": 2016, "event": "Men's +100 kg", "medal": "gold"},
           {"year": 2020, "event": "Men's +100 kg", "medal": "bronze"}]
    got = [{"year": 2012, "event": "Men's +100 kg", "medal": "gold"},
           {"year": 2016, "event": "Men's +100 kg", "medal": "gold"},
           {"year": 2020, "event": "Men's +100 kg", "medal": "bronze"},
           {"year": 2020, "event": "Mixed team", "medal": "gold"}]
    t = compare(ref, got, NATIONS)
    assert (t.units, t.correct, t.extras) == (3, 3, 1)
    t = compare(ref, got[:1] + [{"year": 2016, "event": "Men's +100 kg", "medal": "silver"}], NATIONS)
    assert t.units == 3 and abs(t.correct - (1 + 2 / 3)) < 1e-9 and t.extras == 0


def test_scalar_lists_count_missing_and_extra():
    t = compare({"count": 3, "nations": ["JPN", "RSA", "NED"]}, {"count": 3, "nations": ["Japan", "NED", "China"]}, NATIONS)
    assert (t.units, t.correct, t.extras) == (4, 3, 1)


def test_schema_hides_values():
    s = schema_of({"rows": [{"year": 2000, "nations": 14}], "max_year": 2024, "event": "x"})
    assert s == {"rows": [{"year": "<number>", "nations": "<number>"}], "max_year": "<number>", "event": "<string>"}
    assert "2000" not in json.dumps(s)


def test_status_rules_are_decided_in_code():
    ref = {"question": "q", "status": "not_in_corpus", "answer": None}
    assert grade(ref, {"qid": "a", "status": "not_in_corpus"}, FakeLLM(), NATIONS, NoCache())["score"] == 1
    assert grade(ref, {"qid": "a", "status": "answered", "answer": "x"}, FakeLLM(), NATIONS, NoCache())["score"] == 0
    ref = {"question": "q", "status": "answered", "answer": "Ron Howard"}
    assert grade(ref, {"qid": "a", "status": "not_in_corpus"}, FakeLLM(), NATIONS, NoCache())["score"] == 0


def test_a_stated_fact_needs_its_numbers_in_the_answer():
    ref = {"question": "q", "status": "answered", "answer": "free text",
           "facts": ["Effective on 23 July 2028", "Effective at 22:15 PDT"]}
    llm = FakeLLM(verdicts=[{"n": 1, "verdict": "stated"}, {"n": 2, "verdict": "stated"}])
    out = grade(ref, {"qid": "a", "status": "answered", "answer": "It took effect on 23 July 2028."},
                llm, NATIONS, NoCache())
    assert out["score"] == 0.5 and out["facts"][1]["verdict"] == "absent"


def test_wrong_extras_lower_the_score():
    ref = {"question": "q", "status": "answered", "answer": ["Bob Holden", "Roger B. Wilson"]}
    llm = FakeLLM(parsed=["Bob Holden", "Roger B. Wilson", "Mel Carnahan"])
    out = grade(ref, {"qid": "a", "status": "answered", "answer": "..."}, llm, NATIONS, NoCache())
    assert out["score"] == 0.75 and out["wrong_extra"] == 1

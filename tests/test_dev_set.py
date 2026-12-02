"""The dev set's filter against the hidden questions (eval/make_dev.py). No data files."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from make_dev import near_hidden  # noqa: E402

HIDDEN = ["What is Ann Example's certified split in the men's 10,000 metres?",
          "Who won the women's marathon at the 2028 Summer Olympics?"]


def test_a_question_worded_like_a_hidden_one_is_left_out():
    assert "word overlap" in near_hidden("Who won the men's marathon at the 2028 Summer Olympics?", HIDDEN)


def test_a_question_about_a_person_a_hidden_question_names_is_left_out():
    why = near_hidden("Which of Ann Example's LA 2028 timings are official?", HIDDEN)
    assert why == "names ['Example'] as a hidden question does"  # the possessive ends the name: not 'LA'


def test_an_unrelated_question_is_kept():
    assert near_hidden("How many nations took part in the men's sabre at the 2012 Summer Olympics?", HIDDEN) == ""
    assert near_hidden("Which LA 2028 venue hosted the men's sabre?", HIDDEN) == ""

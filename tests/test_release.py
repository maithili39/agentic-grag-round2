"""Release tooling: the submission checker, --release, the results table, the reproduction check.

A small synthetic submission is built in a temporary directory, checked, then
broken one rule at a time. No TigerGraph and no LLM.
"""
from __future__ import annotations

import json
import sys

import pytest

from agentic.eval import validate
from agentic.eval.metrics import write_metrics
from agentic.eval.reproduce import compare
from agentic.eval.results import table

SETTINGS = {"model": "m", "temperature": 0.0, "seed": 1, "reasoning_effort": "medium", "max_output_tokens": 100,
            "tigergraph": {"host": "h", "graph": "g"}}


def _answer(qid: str) -> tuple[dict, dict]:
    tg = {"step": 2, "tool": "find_events", "tigergraph": True, "query": "find_events", "params": {"year": 2024},
          "rows": 3, "ms": 10.0, "ts": f"2030-01-01T00:00:0{qid[-1]}.000Z"}
    record = {"qid": qid, "status": "answered", "answer": "Japan", "explanation": "Counted golds.",
              "citations": ["D1"], "input_tokens": 300, "output_tokens": 30, "latency_ms": 1000,
              "trace": [{"step": 1, "tool": "plan", "tigergraph": False, "input_tokens": 100, "output_tokens": 10,
                         "ms": 400.0},
                        tg,
                        {"step": 3, "tool": "llm_answer", "tigergraph": False, "input_tokens": 200,
                         "output_tokens": 20, "ms": 550.0}]}
    log = {"ts": tg["ts"], "run_id": "r", "qid": qid, "step": 2, "tool": "find_events", "query": "find_events",
           "params": {"year": 2024}, "rows": 3, "ms": 10.0, "status": "ok"}
    return record, log


@pytest.fixture
def submission(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "corpus.jsonl").write_text(json.dumps({"doc_id": "D1"}) + "\n" + json.dumps({"doc_id": "D2"}) + "\n")
    sub = tmp_path / "submission"
    (sub / "logs").mkdir(parents=True)
    for name, qid in (("public", "p1"), ("hidden", "h1")):
        (data / f"questions_{name}.jsonl").write_text(json.dumps({"qid": qid, "question": "Q?"}) + "\n")
        record, log = _answer(qid)
        (sub / f"answers_{name}.jsonl").write_text(json.dumps(record) + "\n")
        (sub / "logs" / f"tigergraph_query_log_{name}.jsonl").write_text(
            json.dumps({"ts": "x", "qid": "session", "step": 0, "query": "vocabulary"}) + "\n" + json.dumps(log) + "\n")
        (sub / "logs" / f"run_{name}.json").write_text(json.dumps(
            {"runs": [{"run_id": f"{name}-1", "git_commit": "abc123", "git_dirty": False, **SETTINGS}]}))
    write_metrics(sub)
    (sub / "graph_counts.json").write_text(json.dumps({"vertices": {"Event": 1}, "edges": {"MEDAL": 1}}))
    return sub, data


def _validate(monkeypatch, sub, data) -> int:
    monkeypatch.setattr(sys, "argv", ["validate", str(sub), "--questions-dir", str(data),
                                      "--corpus", str(data / "corpus.jsonl")])
    return validate.main()


def _edit(path, change) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_complete_submission_passes(monkeypatch, submission):
    assert _validate(monkeypatch, *submission) == 0


@pytest.mark.parametrize("breakage", [
    "tokens", "query_log", "citation", "dirty", "settings", "metrics", "field"])
def test_each_rule_of_the_brief_is_enforced(monkeypatch, submission, breakage):
    sub, data = submission
    answers = sub / "answers_hidden.jsonl"
    if breakage == "tokens":       # step tokens no longer add up to the answer's totals
        _edit(answers, lambda rows: rows[0].update(input_tokens=301))
    elif breakage == "query_log":  # a TigerGraph step with no log line
        _edit(sub / "logs" / "tigergraph_query_log_hidden.jsonl", lambda rows: rows.pop())
    elif breakage == "citation":   # a citation that is not a corpus document
        _edit(answers, lambda rows: rows[0].update(citations=["D9"]))
    elif breakage == "dirty":      # answers produced by uncommitted code
        path = sub / "logs" / "run_hidden.json"
        path.write_text(json.dumps({"runs": [{"run_id": "h", "git_commit": "abc123", "git_dirty": True,
                                              **SETTINGS}]}))
    elif breakage == "settings":   # the two sets ran with different settings
        path = sub / "logs" / "run_hidden.json"
        path.write_text(json.dumps({"runs": [{"run_id": "h", "git_commit": "abc123", "git_dirty": False,
                                              **SETTINGS, "seed": 2}]}))
    elif breakage == "metrics":    # metrics.json no longer matches the answers
        m = json.loads((sub / "metrics.json").read_text())
        m["hidden"]["latency_ms_p95"] += 1
        (sub / "metrics.json").write_text(json.dumps(m))
    elif breakage == "field":      # an empty explanation
        _edit(answers, lambda rows: rows[0].update(explanation=""))
    if breakage in ("tokens", "citation", "field"):
        write_metrics(sub)  # keep metrics consistent so only the intended rule fails
    assert _validate(monkeypatch, sub, data) == 1


def test_without_the_dataset_the_other_rules_still_apply(monkeypatch, submission):
    sub, _ = submission
    monkeypatch.setattr(sys, "argv", ["validate", str(sub), "--no-dataset"])
    assert validate.main() == 0  # coverage and citations are warnings, not passes
    _edit(sub / "answers_hidden.jsonl", lambda rows: rows[0].update(input_tokens=301))
    write_metrics(sub)
    assert validate.main() == 1


def test_release_refuses_a_partial_set(monkeypatch, tmp_path, capsys):
    from agentic import run
    monkeypatch.setattr(sys, "argv", ["run", str(tmp_path / "q.jsonl"), str(tmp_path / "a.jsonl"),
                                      "--release", "--qids", "x"])
    assert run.main() == 2
    assert "--qids/--limit" in capsys.readouterr().out


def test_results_table_reports_every_set(submission):
    sub, _ = submission
    text = table(json.loads((sub / "metrics.json").read_text()))
    assert "| | Public | Hidden |" in text and "Tokens per question" in text and "—" in text


def test_reproduction_compares_status_answer_citations_and_graph_calls():
    a, _ = _answer("h1")
    same = compare(a, json.loads(json.dumps(a)))
    assert all(same[k] for k in ("status_same", "answer_same", "citations_same", "graph_calls_same"))
    b = json.loads(json.dumps(a))
    b["answer"], b["citations"] = "Japan, with 8 golds", ["D1", "D2"]
    b["trace"][1]["params"] = {"year": 2020}
    diff = compare(a, b)
    assert diff["status_same"] and not diff["answer_same"] and 0 < diff["answer_overlap"] < 1
    assert diff["citations_jaccard"] == 0.5 and not diff["graph_calls_same"]


def test_cost_comes_from_the_prices_the_run_recorded_not_from_the_environment(submission, monkeypatch):
    sub, _ = submission
    for name in ("public", "hidden"):
        path = sub / "logs" / f"run_{name}.json"
        manifest = json.loads(path.read_text())
        manifest["runs"][-1] |= {"model": "m", "price_input_per_m": 1000.0, "price_output_per_m": 2000.0}
        path.write_text(json.dumps(manifest))
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "9")  # another machine's settings
    metrics = write_metrics(sub)
    assert metrics["public"]["cost_usd_total"] == round(300 / 1e6 * 1000 + 30 / 1e6 * 2000, 4)
    assert metrics["pricing"]["usd_per_million_input_tokens"] == 1000.0

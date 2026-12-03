"""Check a submission directory against every rule of the Round 2 brief.

    python -m agentic.eval.validate submission/ [--tag round2-final]

For each answers_<set>.jsonl (public, hidden) in the directory:

    questions     one answer per question of questions_<set>.jsonl, no extras
    fields        every field present and filled; status is answered | partial | not_in_corpus
    trace         steps numbered 1..n; every step has tool, tigergraph and ms;
                  TigerGraph steps have query, params and rows; LLM steps both token counts
    tokens        the LLM steps' tokens add up to the answer's input/output tokens
    timings       the steps' times roughly add up to latency_ms (a warning, as in the brief)
    tigergraph    every answer has a TigerGraph step (a warning: the brief checks those closely)
    query log     every TigerGraph step is a line of logs/tigergraph_query_log_<set>.jsonl
                  (same question, step, timestamp, query, parameters and rows), and every
                  log line belongs to a step
    citations     every cited doc_id is a document of the corpus
    run record    logs/run_<set>.json names a git commit and no uncommitted code

Across sets: both runs used the same commit and settings; metrics.json matches
what the answer files give (agentic.eval.metrics, the same definitions);
graph_counts.json is present. With --tag, the tagged commit has the same code as
the commit the runs recorded.

Exit status 1 if any check fails. Nothing here calls TigerGraph or the LLM. --no-dataset
(for CI, where the organisers' files are not in the repository) skips the question
coverage and citation checks and reports them as warnings.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from agentic.config import CORPUS, ROOT
from agentic.eval.metrics import public_accuracy, run_prices, summarise

STATUSES = {"answered", "partial", "not_in_corpus"}
FIELDS = ("qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens",
          "latency_ms", "trace")
SETTINGS = ("model", "temperature", "seed", "reasoning_effort", "max_output_tokens", "evidence_chars",
            "result_chars", "tigergraph")
CODE_PATHS = ("agentic", "ask.py", "build.sh", "run.sh", "pyproject.toml", "uv.lock", "requirements.lock")
TIMING_BAND = (0.7, 1.05)  # step times / latency_ms


class Report:
    def __init__(self) -> None:
        self.failed = 0
        self.warned = 0

    def check(self, name: str, problems: list[str], warn: bool = False, ok: str = "") -> None:
        if not problems:
            print(f"  PASS  {name}" + (f": {ok}" if ok else ""))
            return
        tag = "WARN" if warn else "FAIL"
        self.warned += warn
        self.failed += not warn
        print(f"  {tag}  {name}: {len(problems)} problem(s), e.g. " + "; ".join(problems[:3]))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def check_set(rep: Report, name: str, answers_path: Path, questions_path: Path | None,
              corpus_ids: set[str] | None) -> dict:
    print(f"\n{name}: {answers_path}")
    rows = load(answers_path)
    out_dir = answers_path.parent
    got = [r.get("qid") for r in rows]
    twice = [f"answered twice: {q}" for q in sorted({q for q in got if got.count(q) > 1})]
    if questions_path is None:
        rep.check("questions", twice + ["no question file (--no-dataset): coverage not checked"], warn=not twice)
    else:
        qids = [q["qid"] for q in load(questions_path)] if questions_path.exists() else []
        problems = [] if qids else [f"no question file at {questions_path}"]
        problems += [f"missing {q}" for q in sorted(set(qids) - set(got))]
        problems += [f"not a question: {q}" for q in sorted(set(got) - set(qids))]
        rep.check("questions", problems + twice, ok=f"{len(rows)} answers, one per question")

    problems = []
    for r in rows:
        q = r.get("qid")
        problems += [f"{q}: no {f}" for f in FIELDS if f not in r]
        if r.get("status") not in STATUSES:
            problems.append(f"{q}: status {r.get('status')!r}")
        if r.get("answer") in (None, "", [], {}):
            problems.append(f"{q}: empty answer")
        if not str(r.get("explanation") or "").strip():
            problems.append(f"{q}: empty explanation")
        if not isinstance(r.get("citations"), list):
            problems.append(f"{q}: citations is not a list")
        elif not r["citations"] and r.get("status") != "not_in_corpus":
            problems.append(f"{q}: {r.get('status')} with no citation")
        if not isinstance(r.get("latency_ms"), int | float) or r["latency_ms"] <= 0:
            problems.append(f"{q}: latency_ms {r.get('latency_ms')!r}")
    rep.check("fields", problems)

    trace_p, token_p, timing_p, no_tg = [], [], [], []
    for r in rows:
        q, steps = r.get("qid"), r.get("trace") or []
        if [s.get("step") for s in steps] != list(range(1, len(steps) + 1)):
            trace_p.append(f"{q}: steps not numbered 1..{len(steps)}")
        for s in steps:
            need = ("tool", "tigergraph", "ms") + (("query", "params", "rows") if s.get("tigergraph") else ())
            trace_p += [f"{q} step {s.get('step')}: no {f}" for f in need if f not in s]
            if ("input_tokens" in s) != ("output_tokens" in s):
                trace_p.append(f"{q} step {s.get('step')}: one token count only")
        tin = sum(s.get("input_tokens", 0) for s in steps)
        tout = sum(s.get("output_tokens", 0) for s in steps)
        if (tin, tout) != (r.get("input_tokens"), r.get("output_tokens")):
            token_p.append(f"{q}: steps {tin}/{tout}, answer {r.get('input_tokens')}/{r.get('output_tokens')}")
        lat = r.get("latency_ms") or 0
        ms = sum(float(s.get("ms") or 0) for s in steps)
        if lat and not TIMING_BAND[0] <= ms / lat <= TIMING_BAND[1]:
            timing_p.append(f"{q}: steps {ms:.0f} ms vs latency {lat} ms")
        if not any(s.get("tigergraph") for s in steps):
            no_tg.append(f"{q}")
    rep.check("trace", trace_p)
    rep.check("tokens", token_p, ok="LLM steps add up to every answer's totals")
    rep.check("timings", timing_p, warn=True, ok=f"step times within {TIMING_BAND} of latency_ms")
    rep.check("tigergraph", no_tg, warn=True, ok="every answer has a TigerGraph step")

    log_path = out_dir / "logs" / f"tigergraph_query_log_{name}.jsonl"
    problems, ok = [], ""
    if not log_path.exists():
        problems.append(f"no query log at {log_path}")
    else:
        log = [x for x in load(log_path) if x.get("qid") != "session"]
        index: dict[tuple, list[dict]] = {}
        for x in log:
            index.setdefault((x.get("qid"), x.get("step")), []).append(x)
        steps = [(r["qid"], s) for r in rows for s in r.get("trace") or [] if s.get("tigergraph")]
        for q, s in steps:
            hit = [x for x in index.get((q, s["step"]), []) if x.get("ts") == s.get("ts")
                   and x.get("query") == s.get("query") and x.get("params") == s.get("params")
                   and x.get("rows") == s.get("rows")]
            if not hit:
                problems.append(f"{q} step {s['step']} ({s.get('query')}) not in the log")
        traced = {(q, s["step"], s.get("ts")) for q, s in steps}
        problems += [f"log line {x.get('qid')} step {x.get('step')} matches no trace step"
                     for x in log if (x.get("qid"), x.get("step"), x.get("ts")) not in traced]
        ok = f"{len(steps)} TigerGraph steps, each one a log line, no stray lines"
    rep.check("query log", problems, ok=ok if not problems else "")

    if corpus_ids is None:
        rep.check("citations", ["no corpus (--no-dataset): not checked"], warn=True)
    else:
        rep.check("citations", [f"{r['qid']}: {c}" for r in rows for c in r.get("citations") or []
                                if c not in corpus_ids], ok="every citation is a corpus document")

    manifest_path = out_dir / "logs" / f"run_{name}.json"
    runs = json.loads(manifest_path.read_text(encoding="utf-8")).get("runs", []) if manifest_path.exists() else []
    problems = [] if runs else [f"no run record at {manifest_path}"]
    for run in runs:
        if not run.get("git_commit"):
            problems.append(f"{run.get('run_id')}: no git commit recorded")
        if run.get("git_dirty"):
            problems.append(f"{run.get('run_id')}: uncommitted code {run.get('uncommitted', [])[:3]}")
    rep.check("run record", problems, ok=f"{len(runs)} run(s), committed code")
    return {"rows": rows, "runs": runs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path, nargs="?", default=ROOT / "submission")
    ap.add_argument("--questions-dir", type=Path, default=CORPUS.parent)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--tag", help="the git tag that should hold the code the runs recorded")
    ap.add_argument("--no-dataset", action="store_true",
                    help="without the organisers' files (CI): skip question coverage and citation checks")
    args = ap.parse_args()

    rep = Report()
    corpus_ids = None if args.no_dataset else {
        json.loads(line)["doc_id"] for line in args.corpus.open(encoding="utf-8") if line.strip()}
    sets = {}
    for name in ("public", "hidden"):
        path = args.submission / f"answers_{name}.jsonl"
        if path.exists():
            questions = None if args.no_dataset else args.questions_dir / f"questions_{name}.jsonl"
            sets[name] = check_set(rep, name, path, questions, corpus_ids)
        else:
            print(f"\n{name}: no answers_{name}.jsonl")
            rep.check(f"answers_{name}.jsonl", [f"missing in {args.submission}"])

    print("\nacross sets")
    runs = [run for s in sets.values() for run in s["runs"]]
    commits = sorted({run.get("git_commit") for run in runs})
    problems = [f"{len(commits)} different commits: {commits}"] if len(commits) > 1 else []
    for key in SETTINGS:
        values = {json.dumps(run.get(key), sort_keys=True) for run in runs}
        if len(values) > 1:
            problems.append(f"{key} differs: {sorted(values)}")
    rep.check("same code and settings", problems, ok=f"commit {((commits or [''])[0] or '?')[:10]}")

    metrics_path = args.submission / "metrics.json"
    problems = []
    if not metrics_path.exists():
        problems.append("no metrics.json")
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for name, s in sets.items():
            acc = public_accuracy(args.submission, s["rows"]) if name == "public" else None
            want = summarise(s["rows"], acc, run_prices(args.submission, name))
            have = metrics.get(name, {})
            problems += [f"{name}.{k}: file {have.get(k)!r}, answers give {v!r}" for k, v in want.items()
                         if have.get(k) != v]
            if name == "hidden" and have.get("accuracy_pct") is not None:
                problems.append("hidden.accuracy_pct must be null")
            if name == "public" and have.get("accuracy_pct") is not None and not have.get("accuracy_method"):
                problems.append("public accuracy has no accuracy_method")
    rep.check("metrics.json", problems, ok="every number recomputed from the answer files")

    counts = args.submission / "graph_counts.json"
    rep.check("graph_counts.json", [] if counts.exists() and json.loads(counts.read_text()).get("vertices")
              else ["missing or empty"], ok="vertex and edge counts by type")

    if args.tag:
        problems = []
        for commit in commits:
            diff = subprocess.run(["git", "diff", "--quiet", commit, args.tag, "--", *CODE_PATHS], cwd=ROOT)
            if diff.returncode != 0:
                problems.append(f"code at {args.tag} differs from the recorded commit {commit[:10]}")
        rep.check(f"tag {args.tag}", problems, ok="same code as the runs recorded")

    print(f"\n{'FAILED' if rep.failed else 'OK'}: {rep.failed} failure(s), {rep.warned} warning(s)")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

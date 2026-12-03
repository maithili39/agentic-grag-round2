"""Answer a question file: `./run.sh questions.jsonl answers.jsonl`.

Writes, next to the answers file:
  answers.jsonl                         one line per question, in the brief's format
  logs/tigergraph_query_log_<set>.jsonl every TigerGraph call, with the qid, step
                                        and timestamp its trace step records
  logs/run_<set>.json                   run manifest: run id, start/end, settings, git commit,
                                        whether the code had uncommitted changes, questions-file hash
  metrics.json                          summary of every answer file in that directory

Resumable: a rerun skips questions already in the answers file unless --fresh.
--release (the submission runs) refuses uncommitted code and partial sets, so the
recorded commit is the code that produced the answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from agentic.agent.agent import Agent
from agentic.agent.tools import Tools
from agentic.config import ROOT, AgentBudget, LLMSettings
from agentic.eval.metrics import write_metrics
from agentic.llm import LLM
from agentic.tg.client import TG


def set_name(path: Path) -> str:
    stem = path.stem.lower().removeprefix("answers_")
    for name in ("public", "hidden"):
        if name in stem:
            return name
    return stem


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""


# Everything that decides an answer. A change here that is not committed means
# the recorded commit did not produce the answers.
CODE_PATHS = ("agentic", "ask.py", "build.sh", "run.sh", "pyproject.toml", "uv.lock", "requirements.lock",
              "docker-compose.yml", ".env.example")


def uncommitted_code() -> list[str]:
    """Modified, staged or untracked files under CODE_PATHS ([] for a clean tree)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *CODE_PATHS], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        return ["(not a git checkout)"]
    return sorted(line[3:] for line in out.splitlines()
                  if line.strip() and "__pycache__" not in line and not line.endswith(".pyc"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--fresh", action="store_true", help="discard existing answers and logs")
    ap.add_argument("--qids", nargs="*", help="only these question ids (development)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--release", action="store_true",
                    help="submission run: refuse uncommitted code and partial question sets")
    args = ap.parse_args()

    commit, dirty = git_commit(), uncommitted_code()
    if args.release:
        problems = ([f"code not committed: {', '.join(dirty[:8])}"] if dirty else []) + \
                   (["no git commit to record"] if not commit else []) + \
                   (["--qids/--limit answer part of the set"] if args.qids or args.limit else [])
        if problems:
            print("--release refused: " + "; ".join(problems), flush=True)
            return 2

    questions = [json.loads(line) for line in args.questions.open(encoding="utf-8") if line.strip()]
    if args.qids:
        questions = [q for q in questions if q["qid"] in set(args.qids)]
    if args.limit:
        questions = questions[:args.limit]

    out_dir = args.answers.resolve().parent
    name = set_name(args.answers)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    query_log = log_dir / f"tigergraph_query_log_{name}.jsonl"
    manifest_path = log_dir / f"run_{name}.json"
    if args.fresh:
        for p in (args.answers, query_log, manifest_path):
            p.unlink(missing_ok=True)

    done = set()
    if args.answers.exists():
        done = {json.loads(line)["qid"] for line in args.answers.open(encoding="utf-8") if line.strip()}
    todo = [q for q in questions if q["qid"] not in done]

    run_id = f"{name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    tg = TG()
    tg.set_log(query_log)
    llm = LLM()
    tools = Tools(tg)
    agent = Agent(tg, llm, tools, run_id)
    s: LLMSettings = llm.settings
    budget = AgentBudget.from_env()

    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"runs": []}
    run = {"run_id": run_id, "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "questions_file": args.questions.name, "questions_sha256": sha256(args.questions),
           "questions": len(todo), "release": args.release,
           "git_commit": commit, "git_dirty": bool(dirty), **({"uncommitted": dirty} if dirty else {}),
           "provider": s.provider, "model": s.model, "temperature": s.temperature, "seed": s.seed,
           "reasoning_effort": s.reasoning_effort, "max_output_tokens": s.max_output_tokens,
           "price_input_per_m": s.price_input_per_m, "price_output_per_m": s.price_output_per_m,
           "tigergraph": {"host": tg.settings.host, "graph": tg.settings.graph}}
    print(f"{run_id}: {len(todo)} question(s) to answer, {len(done)} already done", flush=True)

    wall = time.perf_counter()
    stopped = False
    with args.answers.open("a", encoding="utf-8") as out:
        for n, q in enumerate(todo, 1):
            try:
                record = agent.answer(q["qid"], q["question"])
            except Exception as exc:  # stop cleanly; the next run resumes here
                print(f"stopping at {q['qid']}: {type(exc).__name__}: {str(exc)[:300]}; "
                      f"rerun the same command to resume", flush=True)
                stopped = True
                break
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            steps = record["trace"]
            print(f"[{n}/{len(todo)}] {q['qid']} {record['status']:<13} "
                  f"{record['input_tokens'] + record['output_tokens']:>6} tok "
                  f"{record['latency_ms'] / 1000:>5.1f}s  tg={sum(1 for x in steps if x['tigergraph'])} "
                  f"| {str(record['answer'])[:90]}", flush=True)

    run["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    run["dropped_params"] = sorted(llm.dropped)  # parameters the provider refused, so not sent
    run["evidence_chars"] = budget.evidence_chars
    run["wall_clock_s"] = round(time.perf_counter() - wall, 1)
    manifest["runs"].append(run)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    write_metrics(out_dir)
    print(f"wrote {args.answers} and {out_dir / 'metrics.json'}")
    if stopped:  # incomplete: a non-zero exit, so scripts do not treat the set as answered
        return 3


if __name__ == "__main__":
    sys.exit(main())

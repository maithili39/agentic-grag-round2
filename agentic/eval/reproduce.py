"""Answer submitted questions again and compare with the submitted answers and traces.

    python -m agentic.eval.reproduce submission/answers_hidden.jsonl r2-007 r2-031
    python -m agentic.eval.reproduce submission/answers_hidden.jsonl --random 5

This is the judges' check in the live call. Each question is answered again by
the running system (a new run id, its own query log under runs/reproduce/), and
the two records are compared:

    status        the same status
    answer        the same text, or how much of it is the same (word overlap)
    citations     the same documents
    graph calls   the same TigerGraph queries with the same parameters, in order

The model runs at temperature 0 with a fixed seed, which keeps it close to but
not exactly deterministic, so the report shows what differs rather than only
whether everything does.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path

from agentic.config import CORPUS, ROOT
from agentic.text import words


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def graph_calls(record: dict) -> list[tuple[str, str]]:
    return [(s.get("query", ""), json.dumps(s.get("params"), sort_keys=True))
            for s in record.get("trace") or [] if s.get("tigergraph")]


def compare(old: dict, new: dict) -> dict:
    a, b = words(str(old.get("answer"))), words(str(new.get("answer")))
    cites_a, cites_b = set(old.get("citations") or []), set(new.get("citations") or [])
    calls_a, calls_b = graph_calls(old), graph_calls(new)
    return {
        "status_same": old.get("status") == new.get("status"),
        "answer_same": a == b,
        "answer_overlap": round(SequenceMatcher(None, a, b).ratio(), 3),
        "citations_same": cites_a == cites_b,
        "citations_jaccard": round(len(cites_a & cites_b) / len(cites_a | cites_b), 3) if cites_a | cites_b else 1.0,
        "graph_calls_same": calls_a == calls_b,
        "graph_calls": [len(calls_a), len(calls_b)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path, help="the submitted answers file")
    ap.add_argument("qids", nargs="*")
    ap.add_argument("--random", type=int, default=0, help="also pick this many submitted questions at random")
    ap.add_argument("--questions", type=Path, help="default: questions_<set>.jsonl beside the corpus")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    submitted = {r["qid"]: r for r in load(args.answers)}
    name = args.answers.stem.removeprefix("answers_")
    questions_path = args.questions or CORPUS.parent / f"questions_{name}.jsonl"
    text = {q["qid"]: q["question"] for q in load(questions_path)}
    qids = list(dict.fromkeys(args.qids))
    unknown = [q for q in qids if q not in submitted or q not in text]
    if unknown:
        print(f"not in {args.answers.name} or {questions_path.name}: {unknown}")
        return 2
    if args.random:
        qids += random.sample(sorted(set(submitted) - set(qids)), min(args.random, len(submitted) - len(qids)))
    if not qids:
        print("name question ids or use --random N")
        return 2

    # Imported here so --help and argument errors need no TigerGraph or LLM key.
    from agentic.agent.agent import Agent
    from agentic.agent.tools import Tools
    from agentic.llm import LLM
    from agentic.tg.client import TG

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or ROOT / "runs" / "reproduce" / f"{name}-{stamp}"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    run_id = f"reproduce-{name}-{stamp}-{uuid.uuid4().hex[:6]}"
    tg = TG()
    tg.set_log(out / "logs" / f"tigergraph_query_log_{name}.jsonl")
    agent = Agent(tg, LLM(), Tools(tg), run_id)

    results = []
    print(f"{run_id}: answering {len(qids)} submitted question(s) again\n")
    print(f"{'qid':<14}{'status':<9}{'answer':<16}{'citations':<12}{'graph calls':<14}")
    for qid in qids:
        new = agent.answer(qid, text[qid])
        c = compare(submitted[qid], new)
        results.append({"qid": qid, "comparison": c, "submitted": submitted[qid], "reproduced": new})
        answer = "same" if c["answer_same"] else f"{100 * c['answer_overlap']:.0f}% overlap"
        print(f"{qid:<14}{'same' if c['status_same'] else 'DIFFERS':<9}{answer:<16}"
              f"{'same' if c['citations_same'] else 'J=' + str(c['citations_jaccard']):<12}"
              f"{'same' if c['graph_calls_same'] else '{} vs {}'.format(*c['graph_calls']):<14}", flush=True)
        if not c["status_same"] or not c["answer_same"]:
            print(f"    submitted:  [{submitted[qid]['status']}] {str(submitted[qid]['answer'])[:150]}")
            print(f"    reproduced: [{new['status']}] {str(new['answer'])[:150]}")
    with (out / f"reproduce_{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(results)
    tally = {k: sum(r["comparison"][k] for r in results) for k in
             ("status_same", "answer_same", "citations_same", "graph_calls_same")}
    print(f"\n{n} question(s): status {tally['status_same']}/{n}, answer text {tally['answer_same']}/{n}, "
          f"citations {tally['citations_same']}/{n}, graph calls {tally['graph_calls_same']}/{n} the same; "
          f"details in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

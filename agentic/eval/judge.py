"""Grade an answers file against its reference answers.

    python -m agentic.eval.judge questions.jsonl answers.jsonl [--meta eval/public_meta.jsonl]

Writes judge_<set>.jsonl next to the answers and refreshes metrics.json (public
accuracy only). The rules are in agentic/eval/grade.py. Reference records are
the question file's own lines (qid, question, status, answer) plus optional
metadata (style, facts, struct_key) from --meta or from the record itself; for
the public set the metadata lives in eval/public_meta.jsonl. Grader LLM replies
are cached in data/grader_cache.jsonl, so grading the same answers twice gives
the same result at no cost. Grader tokens are evaluation cost, not the
system's, and are kept out of metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic.config import DATA_DIR, ROOT, LLMSettings
from agentic.eval.grade import GraderCache, Nations, grade
from agentic.eval.metrics import write_metrics

METHOD = ("Fact-by-fact grader (agentic/eval/grade.py). Status in code: a not_in_corpus reference scores 1 "
          "only if the system declined, and declining an answerable question scores 0. Structured references: "
          "the LLM (gpt-oss-120b, temperature 0) only extracts the answer into the reference's JSON shape "
          "without seeing the reference; code compares item by item. Free-text references: atomic facts "
          "written in advance by an AI assistant (eval/public_meta.jsonl), each marked stated/absent/contradicted by the LLM, with every number "
          "in a stated fact required to appear in the answer. score = max(0, (correct - 0.5 x wrong extra "
          "items) / facts). Calibrated against labels written by an AI assistant, not yet reviewed by a "
          "person (eval/calibration_public.jsonl).")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def references(questions: Path, meta: Path | None) -> dict[str, dict]:
    refs = {q["qid"]: dict(q) for q in load(questions)}
    if meta is None and (ROOT / "eval" / f"{questions.stem.replace('questions_', '')}_meta.jsonl").exists():
        meta = ROOT / "eval" / f"{questions.stem.replace('questions_', '')}_meta.jsonl"
    if meta:
        for m in load(meta):
            if m["qid"] in refs:
                refs[m["qid"]].update({k: v for k, v in m.items() if k != "qid"})
    for r in refs.values():
        if "struct_key" in r:
            key = r.pop("struct_key")
            r["struct"] = {key: r["answer"][key]} if key else None
    return refs


def set_name(answers: Path) -> str:
    return answers.stem.replace("answers_", "")


def judge(questions: Path, answers_path: Path, meta: Path | None = None, llm=None,
          quiet: bool = False) -> list[dict]:
    from agentic.llm import LLM

    refs = references(questions, meta)
    answers = load(answers_path)
    if not answers:
        raise SystemExit(f"{answers_path} has no answers to grade")
    nations = Nations.load(ROOT / "eval" / "ioc_codes.json")
    cache = GraderCache(DATA_DIR / "grader_cache.jsonl")
    llm = llm or LLM(LLMSettings.for_grader())  # the grader keeps its calibrated model
    rows = []
    for a in answers:
        ref = refs[a["qid"]]
        row = grade(ref, a, llm, nations, cache)
        row["style"] = ref.get("style", "")
        gold, cited = set(ref.get("gold_doc_ids") or []), set(a.get("citations") or [])
        row["citation_precision"] = round(len(gold & cited) / len(cited), 3) if cited and gold else None
        row["citation_recall"] = round(len(gold & cited) / len(gold), 3) if gold else None
        row["method"] = METHOD
        rows.append(row)
        if not quiet:
            print(f"{a['qid']} {row['score']:.2f} {row['expected_status']:>13}/{str(row['status']):<13} "
                  f"{row['reason'][:110]}")
    out = answers_path.parent / f"judge_{set_name(answers_path)}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not quiet:
        print(f"accuracy {100 * sum(r['score'] for r in rows) / len(rows):.1f}% over {len(rows)}"
              f"  (grader tokens this run: {cache.tokens})  -> {out}")
    if set_name(answers_path) == "public":
        write_metrics(answers_path.parent)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--meta", type=Path, default=None)
    args = ap.parse_args()
    judge(args.questions, args.answers, args.meta)


if __name__ == "__main__":
    main()

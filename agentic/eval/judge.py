"""Public-set accuracy: grade each answer against the published answer key.

    python -m agentic.eval.judge questions_public.jsonl submission/answers_public.jsonl

Mirrors how the organisers say they score: fact by fact with partial credit,
lists must be complete and wrong items lower the score, and a not_in_corpus
question is right only when the system declines. The grader is an LLM given the
reference answer, the reference status and the organisers' note. Its tokens are
evaluation cost, not the system's, and are kept out of metrics.json.

Writes judge_public.jsonl next to the answers and refreshes metrics.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from agentic.eval.metrics import write_metrics
from agentic.llm import LLM

METHOD = ("LLM grader (same model, temperature 0) compares each answer with the published answer "
          "fact by fact: score = facts stated correctly / facts in the reference, minus half a fact per "
          "wrong extra list item, floored at 0; a not_in_corpus reference scores 1 only if the system "
          "declined (status not_in_corpus) and 0 otherwise; an answer to a question whose reference has "
          "an answer scores 0 if the system declined. accuracy_pct is the mean score x 100.")

PROMPT = """Grade a system's answer against the reference answer for one question.

Question: {question}
Reference status: {ref_status}
Reference answer: {ref_answer}
Reference note: {note}

System status: {status}
System answer: {answer}
System explanation: {explanation}

Rules:
1. Reference status not_in_corpus: score 1 if the system status is not_in_corpus, otherwise 0.
2. Otherwise, if the system status is not_in_corpus: score 0.
3. Otherwise list the reference's atomic facts (each list item with its fields, each name, number, year, place, cause). Count how many the system states correctly (ignore case, accents, punctuation and trivial spelling variants; numbers and years must match; an NOC code matches its country name). Count wrong extra items the system adds to a list the reference gives in full.
4. score = max(0, (correct - 0.5 * wrong_extra) / total). Extra explanation that does not contradict the reference is not penalised. For a partial reference, saying correctly what is missing counts as a fact.
Reply with JSON only: {{"facts_total": n, "facts_correct": n, "wrong_extra": n, "score": number, "reason": "one sentence"}}"""


def main() -> None:
    questions_path, answers_path = Path(sys.argv[1]), Path(sys.argv[2])
    ref = {q["qid"]: q for q in map(json.loads, questions_path.open(encoding="utf-8"))}
    answers = [json.loads(line) for line in answers_path.open(encoding="utf-8") if line.strip()]
    out_path = answers_path.parent / "judge_public.jsonl"
    llm = LLM()
    total = 0.0
    rows: list[dict] = []
    with out_path.open("w", encoding="utf-8") as out:
        for a in answers:
            q = ref[a["qid"]]
            prompt = PROMPT.format(
                question=q["question"], ref_status=q["status"],
                ref_answer=json.dumps(q["answer"], ensure_ascii=False), note=q.get("note") or "none",
                status=a["status"], answer=a["answer"] if isinstance(a["answer"], str) else json.dumps(a["answer"]),
                explanation=a.get("explanation", ""))
            c = llm.complete([{"role": "user", "content": prompt}], json_mode=True, reasoning_effort="medium")
            verdict = c.json()
            score = verdict.get("score")
            try:
                score = max(0.0, min(1.0, float(score)))
            except (TypeError, ValueError):
                score = 0.0
            # Status rules are applied here too, so the grader cannot overrule them.
            if q["status"] == "not_in_corpus":
                score = 1.0 if a["status"] == "not_in_corpus" else 0.0
            elif a["status"] == "not_in_corpus":
                score = 0.0
            total += score
            gold, cited = set(q.get("gold_doc_ids") or []), set(a.get("citations") or [])
            row = {"qid": a["qid"], "score": round(score, 3), "expected_status": q["status"],
                   "status": a["status"], "reason": verdict.get("reason", ""), "method": METHOD,
                   "citation_precision": round(len(gold & cited) / len(cited), 3) if cited and gold else None,
                   "citation_recall": round(len(gold & cited) / len(gold), 3) if gold else None,
                   "judge_tokens": c.input_tokens + c.output_tokens}
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{a['qid']} {score:.2f} {q['status']:>13}/{a['status']:<13} {verdict.get('reason', '')[:100]}")
    print(f"accuracy {100 * total / len(answers):.1f}% over {len(answers)}")
    prec = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    rec = [r["citation_recall"] for r in rows if r["citation_recall"] is not None]
    if prec and rec:
        print(f"citations vs gold_doc_ids: precision {sum(prec) / len(prec):.2f}, recall {sum(rec) / len(rec):.2f}")
    status_ok = sum(r["status"] == r["expected_status"] for r in rows)
    print(f"status agreement {status_ok}/{len(rows)}")
    write_metrics(answers_path.parent)


if __name__ == "__main__":
    main()

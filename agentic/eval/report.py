"""One evaluation report over one or more repeated runs of a question set.

    python -m agentic.eval.report questions.jsonl runs/eval/public     # rep1/, rep2/, ... inside

Each rep directory holds answers_<set>.jsonl and judge_<set>.jsonl (from
./eval.sh). Prints and writes report_<set>.json next to the reps:

    accuracy        mean score per rep, and by question style
    status          expected vs returned status
    evidence        citation precision/recall against the reference documents,
                    and retrieval recall: reference documents any tool returned
    failures        each imperfect answer tagged with why it lost points
    stability       across reps: same status, same score, same answer text
    cost            tokens, latency, LLM calls, TigerGraph queries per question
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from agentic.eval.metrics import summarise


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def tag_failure(ref: dict, ans: dict, j: dict) -> list[str]:
    """Why an answer lost points; several tags can apply."""
    tags = []
    exp, got = ref["status"], ans["status"]
    if exp == "not_in_corpus" and got != "not_in_corpus":
        tags.append("invented: answered an unanswerable question")
    elif exp != "not_in_corpus" and got == "not_in_corpus":
        tags.append("false decline: answerable question declined")
    elif exp != got:
        tags.append(f"status {got} (expected {exp})")
    gold = set(ref.get("gold_doc_ids") or [])
    seen = set(ans.get("evidence_doc_ids") or [])
    if gold and "evidence_doc_ids" in ans and not gold <= seen:
        tags.append(f"retrieval miss: {len(gold - seen)}/{len(gold)} reference docs never returned")
    elif gold and gold & seen and not gold & set(ans.get("citations") or []):
        tags.append("citation miss: reference docs returned but not cited")
    if j.get("wrong_extra"):
        tags.append(f"wrong extra items: {j['wrong_extra']}")
    facts = j.get("facts") or []
    if any(f["verdict"] == "contradicted" for f in facts):
        tags.append("contradicts a reference fact")
    if any(f["verdict"] == "absent" for f in facts):
        tags.append("omits reference facts")
    reason = j.get("reason", "")
    if "expected" in reason or "missing" in reason or "partly right" in reason:
        tags.append("structured facts wrong or missing")
    return tags or ["other"]


def report(questions: Path, root: Path) -> dict:
    refs = {q["qid"]: q for q in load(questions)}
    reps = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("rep"))
    name = None
    runs = []
    for rep in reps:
        files = sorted(rep.glob("answers_*.jsonl"))
        if not files:
            continue
        name = files[0].stem.replace("answers_", "")
        jpath = rep / f"judge_{name}.jsonl"
        if not jpath.exists():
            continue
        runs.append({"rep": rep.name, "answers": {a["qid"]: a for a in load(files[0])},
                     "judge": {j["qid"]: j for j in load(jpath)}})
    if not runs:
        raise SystemExit(f"no graded reps under {root}")

    out: dict = {"set": name, "questions": len(refs), "reps": len(runs)}
    accs = [100 * float(np.mean([r["judge"][q]["score"] for q in r["judge"]])) for r in runs]
    out["accuracy_pct_per_rep"] = [round(a, 1) for a in accs]
    out["accuracy_pct_mean"] = round(float(np.mean(accs)), 1)

    by_style: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        for q, j in r["judge"].items():
            by_style[refs[q].get("style") or j.get("style") or "?"].append(j["score"])
    out["accuracy_by_style"] = {s: {"n": len(v) // len(runs), "pct": round(100 * float(np.mean(v)), 1)}
                                for s, v in sorted(by_style.items())}

    first = runs[0]
    out["status_expected_to_returned"] = dict(Counter(
        f"{refs[q]['status']} -> {a['status']}" for q, a in first["answers"].items()))

    prec, rec, retr = [], [], []
    for q, a in first["answers"].items():
        gold = set(refs[q].get("gold_doc_ids") or [])
        if not gold:
            continue
        cited = set(a.get("citations") or [])
        rec.append(len(gold & cited) / len(gold))
        if cited:
            prec.append(len(gold & cited) / len(cited))
        if "evidence_doc_ids" in a:
            retr.append(len(gold & set(a["evidence_doc_ids"])) / len(gold))
    out["evidence"] = {"citation_precision": round(float(np.mean(prec)), 3) if prec else None,
                       "citation_recall": round(float(np.mean(rec)), 3) if rec else None,
                       "retrieval_recall": round(float(np.mean(retr)), 3) if retr else None}

    failures = []
    tag_count: Counter = Counter()
    for q, j in sorted(first["judge"].items()):
        if j["score"] >= 1:
            continue
        tags = tag_failure(refs[q], first["answers"][q], j)
        tag_count.update(t.split(":")[0] for t in tags)
        failures.append({"qid": q, "style": refs[q].get("style") or j.get("style"), "score": j["score"], "tags": tags,
                         "question": refs[q]["question"][:140]})
    out["failure_tags"] = dict(tag_count.most_common())
    out["failures"] = failures

    if len(runs) > 1:
        qids = list(first["answers"])
        same_status = sum(len({r["answers"][q]["status"] for r in runs}) == 1 for q in qids)
        same_score = sum(max(r["judge"][q]["score"] for r in runs) - min(r["judge"][q]["score"] for r in runs) <= 0.01
                         for q in qids)
        same_text = sum(len({str(r["answers"][q]["answer"]) for r in runs}) == 1 for q in qids)
        out["stability"] = {"same_status_pct": round(100 * same_status / len(qids), 1),
                            "same_score_pct": round(100 * same_score / len(qids), 1),
                            "same_answer_text_pct": round(100 * same_text / len(qids), 1),
                            "unstable": [q for q in qids if max(r["judge"][q]["score"] for r in runs)
                                         - min(r["judge"][q]["score"] for r in runs) > 0.01]}

    s = summarise(list(first["answers"].values()))
    out["cost"] = {k: s[k] for k in ("tokens_per_question_avg", "latency_ms_avg", "latency_ms_p50", "latency_ms_p95",
                                     "llm_calls_per_question_avg", "tigergraph_queries_per_question_avg",
                                     "answers_with_tigergraph_step", "cost_usd_total")}
    (root / f"report_{name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def show(r: dict) -> None:
    print(f"== {r['set']}: {r['questions']} questions, {r['reps']} rep(s)")
    print(f"accuracy {r['accuracy_pct_mean']}%  per rep {r['accuracy_pct_per_rep']}")
    for s, v in r["accuracy_by_style"].items():
        print(f"  {s:<16} {v['pct']:>5.1f}%  (n={v['n']})")
    print("status:", r["status_expected_to_returned"])
    print("evidence:", r["evidence"])
    if "stability" in r:
        st = r["stability"]
        print(f"stability: status {st['same_status_pct']}%, score {st['same_score_pct']}%, "
              f"answer text {st['same_answer_text_pct']}%; unstable: {st['unstable']}")
    print("cost:", r["cost"])
    print("failure tags:", r["failure_tags"])
    for f in r["failures"]:
        print(f"  {f['qid']} {f['score']:.2f} [{f['style']}] {'; '.join(f['tags'])}")


if __name__ == "__main__":
    show(report(Path(sys.argv[1]), Path(sys.argv[2])))

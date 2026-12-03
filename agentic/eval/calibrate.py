"""How far the grader is from labels written by an AI assistant.

    python -m agentic.eval.calibrate runs/dev/judge_public.jsonl [eval/calibration_public.jsonl]

The grader is trusted only if it agrees with a careful separate grading: reports the
mean absolute difference, how many questions are within 0.1 and 0.25, and every
question where they differ by more than 0.1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from agentic.config import ROOT


def load(path: Path) -> dict[str, dict]:
    return {r["qid"]: r for r in map(json.loads, path.open(encoding="utf-8")) if r}


def calibrate(judge_path: Path, labels_path: Path) -> dict:
    judged, labels = load(judge_path), load(labels_path)
    qids = [q for q in labels if q in judged]
    diffs = {q: judged[q]["score"] - labels[q]["score"] for q in qids}
    n = len(qids) or 1
    report = {
        "questions": len(qids),
        "grader_accuracy_pct": round(100 * sum(judged[q]["score"] for q in qids) / n, 1),
        "hand_label_accuracy_pct": round(100 * sum(labels[q]["score"] for q in qids) / n, 1),
        "mean_abs_diff": round(sum(abs(d) for d in diffs.values()) / n, 3),
        "within_0.1": sum(abs(d) <= 0.1 for d in diffs.values()),
        "within_0.25": sum(abs(d) <= 0.25 for d in diffs.values()),
        "disagreements": [{"qid": q, "grader": judged[q]["score"], "label": labels[q]["score"],
                           "grader_reason": judged[q].get("reason", "")[:200], "label_why": labels[q]["why"]}
                          for q in qids if abs(diffs[q]) > 0.1],
    }
    return report


if __name__ == "__main__":
    j = Path(sys.argv[1])
    lab = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "eval" / "calibration_public.jsonl"
    r = calibrate(j, lab)
    print(json.dumps({k: v for k, v in r.items() if k != "disagreements"}, indent=2))
    for d in r["disagreements"]:
        print(f"- {d['qid']}: grader {d['grader']} vs label {d['label']}\n    grader: {d['grader_reason']}\n    label:  {d['label_why']}")

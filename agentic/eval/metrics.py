"""metrics.json, computed only from the answer files (and, for public accuracy, the judge file).

    python -m agentic.eval.metrics submission/

Every number except accuracy is recomputable from the answers alone, which is
how the organisers check it. Definitions are written into the file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from agentic.config import llm_prices

DEFINITIONS = {
    "tokens": "input_tokens/output_tokens summed over every LLM call of the question, as billed by the provider",
    "latency_ms_p50/p95": "numpy.percentile (linear interpolation) over per-question latency_ms",
    "llm_calls_per_question_avg": "trace steps carrying input_tokens, averaged",
    "tigergraph_queries_per_question_avg": "trace steps with tigergraph=true, averaged",
    "total_run_time_s": "sum of per-question latency_ms / 1000 (wall clock of each question)",
    "cost_usd_total": "tokens x the provider's list price per million tokens (see pricing)",
}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def run_prices(out_dir: Path, name: str) -> tuple[str, float, float]:
    """(model, USD per million input tokens, per million output tokens) the run recorded, so
    the cost is recomputed from the submission alone; the settings' prices if it recorded none."""
    path = out_dir / "logs" / f"run_{name}.json"
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.exists() else []
    for run in reversed(runs):
        if "price_input_per_m" in run:
            return run["model"], run["price_input_per_m"], run["price_output_per_m"]
    return llm_prices()


def summarise(rows: list[dict], accuracy: dict | None = None,
              prices: tuple[str, float, float] | None = None) -> dict:
    _, price_in, price_out = prices or llm_prices()
    lat = [r["latency_ms"] for r in rows]
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    n = len(rows) or 1
    llm_calls = [sum(1 for s in r["trace"] if "input_tokens" in s) for r in rows]
    tgq = [sum(1 for s in r["trace"] if s.get("tigergraph")) for r in rows]
    out = {
        "questions": len(rows),
        "accuracy_pct": accuracy.get("accuracy_pct") if accuracy else None,
    }
    if accuracy:
        out["accuracy_method"] = accuracy["method"]
    out.update({
        "answered": sum(r["status"] == "answered" for r in rows),
        "partial_answers": sum(r["status"] == "partial" for r in rows),
        "not_in_corpus_answers": sum(r["status"] == "not_in_corpus" for r in rows),
        "input_tokens_total": tin,
        "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n, 1),
        "latency_ms_avg": round(float(np.mean(lat)), 1) if lat else 0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else 0,
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else 0,
        "llm_calls_per_question_avg": round(sum(llm_calls) / n, 2),
        "tigergraph_queries_per_question_avg": round(sum(tgq) / n, 2),
        "trace_steps_per_question_avg": round(sum(len(r["trace"]) for r in rows) / n, 2),
        "answers_with_tigergraph_step": sum(1 for q in tgq if q > 0),
        "total_run_time_s": round(sum(lat) / 1000, 1),
        "cost_usd_total": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 4),
        "cost_usd_per_question_avg": round((tin / 1e6 * price_in + tout / 1e6 * price_out) / n, 5),
    })
    return out


def public_accuracy(out_dir: Path, rows: list[dict]) -> dict | None:
    path = out_dir / "judge_public.jsonl"
    if not path.exists():
        return None
    judged = {j["qid"]: j for j in load(path)}
    if not all(r["qid"] in judged for r in rows):
        return None
    scores = [judged[r["qid"]]["score"] for r in rows]
    return {
        "accuracy_pct": round(100 * sum(scores) / len(scores), 1),
        "method": judged[rows[0]["qid"]].get("method", "LLM judge against the published answers"),
    }


def write_metrics(out_dir: Path) -> dict:
    metrics: dict = {}
    prices = None
    for path in sorted(out_dir.glob("answers_*.jsonl")):
        name = path.stem.replace("answers_", "")
        rows = load(path)
        acc = public_accuracy(out_dir, rows) if name == "public" else None
        prices = run_prices(out_dir, name)
        metrics[name] = summarise(rows, acc, prices)
    model, price_in, price_out = prices or llm_prices()
    metrics["pricing"] = {"model": model, "usd_per_million_input_tokens": price_in,
                          "usd_per_million_output_tokens": price_out}
    metrics["definitions"] = DEFINITIONS
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    print(json.dumps(write_metrics(Path(sys.argv[1] if len(sys.argv) > 1 else "submission")), indent=2))

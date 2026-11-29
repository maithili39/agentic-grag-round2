#!/usr/bin/env bash
# ./run.sh questions.jsonl answers.jsonl
# Answers every question with the agent; writes the answers, the TigerGraph
# query log and metrics.json next to the answers file. Rerun to resume.
set -euo pipefail
IN="$(realpath "${1:?usage: ./run.sh questions.jsonl answers.jsonl}")"
OUT="$(realpath -m "${2:?usage: ./run.sh questions.jsonl answers.jsonl}")"
shift 2
cd "$(dirname "$0")"
mkdir -p "$(dirname "$OUT")"
exec .venv/bin/python -m agentic.run "$IN" "$OUT" "$@"

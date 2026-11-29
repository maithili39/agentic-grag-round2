#!/usr/bin/env bash
# Evaluate the system on a question set with reference answers:
#
#   ./eval.sh questions.jsonl runs/eval/public [repeats]
#
# For each repeat: ./run.sh into <dir>/rep<N>/, then the fact-by-fact grader
# (agentic/eval/judge.py). Finally one report over all repeats: accuracy by
# question style, status agreement, citation and retrieval recall, failure
# tags, run-to-run stability and cost (agentic/eval/report.py). Reruns resume:
# a run that stops early (e.g. on the LLM provider's quota) exits non-zero and
# stops the script, and the same command continues where it stopped.
set -euo pipefail
IN="$(realpath "${1:?usage: ./eval.sh questions.jsonl out_dir [repeats]}")"
OUT="$(realpath -m "${2:?usage: ./eval.sh questions.jsonl out_dir [repeats]}")"
REPEATS="${3:-1}"
cd "$(dirname "$0")"
NAME="$(basename "$IN" .jsonl)"; NAME="${NAME#questions_}"; NAME="${NAME%_questions}"
for r in $(seq 1 "$REPEATS"); do
  echo "== $NAME rep $r/$REPEATS"
  ./run.sh "$IN" "$OUT/rep$r/answers_$NAME.jsonl"
  .venv/bin/python -m agentic.eval.judge "$IN" "$OUT/rep$r/answers_$NAME.jsonl" >/dev/null
done
.venv/bin/python -m agentic.eval.report "$IN" "$OUT"

#!/usr/bin/env bash
# One-command build:  ./build.sh corpus.jsonl
#
#   1. Python environment from the lock file (uv if present, else venv + pip)
#   2. TigerGraph: starts the local Community Edition container unless TG_HOST
#      in .env points somewhere else (e.g. TigerGraph Cloud)
#   3. corpus -> typed property graph, with the claims layer (deterministic; the
#      claims of source records come from a committed cache, so no LLM call
#      unless a record's text is new)
#   4. corpus -> chunks + local embeddings (cached; only new text is embedded)
#   5. schema, installed queries, bulk load, count check -> submission/graph_counts.json
set -euo pipefail
CORPUS="$(realpath "${1:?usage: ./build.sh corpus.jsonl}")"
cd "$(dirname "$0")"

# Every build makes .venv match the lock exactly. A missing, broken (e.g. copied
# from another machine) or stale environment is repaired, never silently reused.
echo "== python environment from the lock file"
if [ -e .venv ] && ! .venv/bin/python -c "import sys; assert sys.version_info[:2] == (3, 12)" 2>/dev/null; then
  echo "   .venv is not a working Python 3.12 environment here; recreating it"
  rm -rf .venv
fi
if command -v uv >/dev/null 2>&1; then
  uv sync --frozen --python 3.12
else
  [ -d .venv ] || python3.12 -m venv .venv
  .venv/bin/pip install -q -r requirements.lock
fi
[ -f .env ] || { echo "no .env: copy .env.example to .env and fill in the LLM key (GEMINI_API_KEY for the submitted settings)"; exit 1; }

TG_HOST_VALUE="$(grep -E '^TG_HOST=' .env | cut -d= -f2- || true)"
if [ -z "$TG_HOST_VALUE" ] || [[ "$TG_HOST_VALUE" == *localhost* ]] || [[ "$TG_HOST_VALUE" == *127.0.0.1* ]]; then
  echo "== starting TigerGraph Community Edition (docker compose)"
  docker compose up -d
fi
echo "== waiting for TigerGraph"
.venv/bin/python -m agentic.tg.wait

echo "== source-record claims (cached in agentic/ingest/claims_cache.jsonl; the LLM only for new text)"
.venv/bin/python -m agentic.ingest.claims "$CORPUS"
echo "== building the graph from $CORPUS"
.venv/bin/python -m agentic.ingest.build_graph "$CORPUS"
echo "== chunking and embedding"
.venv/bin/python -m agentic.ingest.vectors "$CORPUS"
echo "== loading TigerGraph"
.venv/bin/python -m agentic.tg.load
echo "== build complete"

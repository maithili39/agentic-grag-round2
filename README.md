# Agentic GraphRAG on TigerGraph — Round 2

An agent that answers questions over a 3,530-document corpus by planning its own
TigerGraph queries, weighing sources that disagree, and saying plainly what the
corpus cannot establish. Answers cite the documents that support them, and each has a full trace:
each LLM call with its tokens, each TigerGraph query with its parameters, rows and
time.

```
./build.sh corpus.jsonl
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
```

Design in detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Numbers: [Results](#results).

## What is submitted

| Item | Where |
|---|---|
| Architecture: documents to graph, tools, how the agent decides | [below](#architecture) |
| Answers to the public and hidden questions | [answers_public.jsonl](submission/answers_public.jsonl), [answers_hidden.jsonl](submission/answers_hidden.jsonl) |
| Summary of both runs | [metrics.json](submission/metrics.json) |
| Code that produced both answer files | git tag `round2-final-3`, whose history holds the exact commit; each run's commit and settings are in [run_public.json](submission/logs/run_public.json) and [run_hidden.json](submission/logs/run_hidden.json) |
| TigerGraph query log | `submission/logs/tigergraph_query_log_*.jsonl`, timestamped client requests matching every TigerGraph trace step |
| Vertex and edge counts | [graph_counts.json](submission/graph_counts.json) |

---

## Architecture

```
corpus.jsonl ──► build_graph.py ────────► typed property graph ──┐
                 (rules over each          14 vertex types,       │
                  document's structure)    22 edge types          │
             ├──► claims.py, evidence.py ► 206 claims, resolved:  ├─► TigerGraph
             │    (source facts, cached    SUPERSEDES / REPEATS / │   (15 installed GSQL
             │     LLM extraction)         CONFIRMS edges         │    queries + vector index)
             └──► vectors.py ───────────► 22,690 chunks with ────┘
                  (local ONNX)             384-d embeddings

question ─► plan ─► tool calls ─► installed queries on TigerGraph ─► rows
              ▲                                                       │
              └──── evaluate: more calls, or the final answer ◄───────┘
```

### How documents become graph data

Deterministic rules over each document's own structure (infobox fields, title
pattern, result tables, the `Source:`/`Published:` header of source records):

| Documents | Graph |
|---|---|
| 2,727 Olympic event articles | `Event` linked to `Games`, `Sport`, `Venue`, `EventSeries` (the same event across Games); `MEDAL` edges to `Athlete` and `WON_BY_NATION` edges to `Nation`; `PLACED` edges from result tables |
| 546 film articles | `Film` with release date, budget and gross parsed; `DIRECTED_BY`, `STARRING` to `Person` |
| 73 officeholder articles | one `OfficeTerm` per office block with dates and computed length; predecessor and successor as `Person` edges |
| 39 LA 2028 source records | `SourceRecord` with publisher, publication time (local and UTC) and a signed/certified/binding flag; `ABOUT` the events it names, `MENTIONS` the athletes |
| all 3,530 documents | `Doc` and its `Chunk`s, each chunk with text and a vector in TigerGraph's vector index |
| each source record, and the articles of the events they are about | `Claim`s, one per stated fact (place, medal count, venue, start time, competitors, registrations, incident, timing, eligibility, nationality…). Each carries its source's authority tier, publication and effective time, and an exact quote. `SUPERSEDES`, `REPEATS` and `CONFIRMS` edges record how the claims about one fact relate |

Nothing is imputed: a missing figure stays missing, so an answer can say so.

**Claims and source authority**
- [agentic/ingest/authority.py](agentic/ingest/authority.py) gives each source record a tier,
  from a fixed vocabulary of source types:
  - decision (signed, certified, binding, jury);
  - official record (timing data, registrations, schedules, logs);
  - media;
  - provisional (drafts, boards marked provisional, open queries);
  - unofficial (blogs, fans, aggregators, newsletters, automated emails).

  A claim's own qualifier ("approx.", "projected", "could not be verified") caps its tier.
- [agentic/ingest/claims.py](agentic/ingest/claims.py) extracts each record's claims with the
  LLM once, at build time, with a fixed attribute vocabulary. Every claim must quote the record
  word for word, and its number or time must appear in the quote, or it is dropped. The
  extractions are committed ([claims_cache.jsonl](agentic/ingest/claims_cache.jsonl)), so
  rebuilds are deterministic and need no LLM call.
- Event articles contribute their infobox facts as final-record claims.
- [agentic/ingest/evidence.py](agentic/ingest/evidence.py) resolves each fact: the
  highest-tier claim wins, and among equals the one effective last. An official "not
  recorded" makes the fact not established. The same rules run at build time (the
  `SUPERSEDES` / `REPEATS` edges) and in the `evidence` tool, which can re-resolve `as_of` a date.

### The agent's tools

Fourteen general tools over 15 installed GSQL queries; none knows a question type.

| Tool | Use |
|---|---|
| `find_events` | events by sport, Games, name, winning nation; sorted by nations/competitors |
| `medal_table` | medals counted per nation or per athlete |
| `repeat_winners` | the same event won at several Games |
| `event_history` | every edition of an event, with the most and fewest nations |
| `athlete_medals` | an athlete's medals and placings |
| `games_step` | the next/previous Games, from the corpus |
| `read_document` | a document's text, or the passages relevant to a focus |
| `text_search` | words across all text, fused with vector similarity; when few documents hold every word, all of them are shown |
| `semantic_search` | TigerGraph vector search |
| `source_records` | LA 2028 source records: every record about an event, or naming an athlete with the rest about the same event, or found by words and date |
| `evidence` | every claim about an event's facts, resolved per fact. It gives the accepted value and, for each other claim, why it differs: lower authority, superseded, published after the decision, repeats an earlier record, another population. With `as_of`, the resolution at a point in time |
| `find_films` | films by title/director/actor with gross/budget ratios |
| `person_info` | a person's infobox and films |
| `office_terms` | offices, terms, lengths, predecessors and successors |

Counting, grouping, sorting and extremes run in GSQL; the model reads results, it
does not compute them.

### How it decides what to do next

1. **Plan** — one LLM call reads the question and requests every tool call it needs (up to five, run together).
2. **Act** — each call runs installed queries on TigerGraph; each query is a trace step and a query-log line.
3. **Evaluate** — the model reads the results and either asks for more (retry with other words, read an article, fetch the sources behind a result) or answers. An LA 2028 event's results carry its *Resolved evidence*: for each disputed fact, the accepted value and why every other source differs. A call repeated within the question is answered from its earlier result (`repeat_call` step), not queried again.
4. **Stop** — when the evidence answers the question; at most five LLM calls before the status check (plus up to four retries of a rejected generation, tokens counted), the last must answer; an answer before any query is refused. The answer names each disagreeing source and why it differs (`SOURCES`, appended to the answer).
5. **Status check** — every answered or partial draft gets one small model call (about 550 tokens) on what the draft gives: the value asked for, a definite yes/no, part of it, or nothing established; code sets `not_in_corpus` or `partial` from that (`status_check` step).
6. **Answer check** — a deterministic step keeps only citations of documents the model was actually shown. An answer that cites none is asked for its documents once, and is not kept without any. An attempt that ends without a readable answer, or an unreachable database, is an error to run again, never `not_in_corpus`.

The prompt carries general rules of evidence from the brief (official decisions
outrank provisional and unofficial reports; later publication of old data does not
win; apply effective times; keep registrations, starters and estimates apart;
missing evidence is not evidence of absence). It names no event, athlete, document or answer.

---

## Setup

Requirements: Docker (for TigerGraph Community Edition) and Python 3.12 (`uv` is
used if installed). Or a TigerGraph Cloud workspace instead of Docker.

```bash
cp .env.example .env        # set GEMINI_API_KEY; TigerGraph defaults are for the local container
./build.sh /path/to/corpus.jsonl
```

**Windows:** run both scripts from WSL 2 (Ubuntu). Use Docker Desktop with the WSL 2
backend and turn on *Settings → Resources → WSL integration* for the distro. TigerGraph
needs more memory than WSL's default (half the RAM): on an 8 GB machine, put
`[wsl2]` / `memory=6GB` / `swap=8GB` in `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown`.
Measured on a 4-core-class laptop (i5-1235U, 6 GB to WSL): `build.sh` takes about 14
minutes, most of it starting TigerGraph and installing the queries; building the graph and
its vectors from the corpus takes about 15 seconds of that.

`build.sh` makes `.venv` match the lock exactly (`uv sync --frozen` from `uv.lock`, or
pip from `requirements.lock`, its exported copy, when `uv` is absent), starts TigerGraph
(`docker-compose.yml`, image `tigergraph/community:4.2.5`), builds the graph,
embeds the chunks, applies the schema, installs the queries, loads everything,
checks the counts and writes `submission/graph_counts.json`.

**The build calls no model for the Round 2 corpus.** Two steps would: the claims of the
39 LA 2028 source records are extracted by the LLM, and the 22,690 chunks are embedded by a
local ONNX model. Both results ship with the code, keyed by a hash of the exact text
([claims_cache.jsonl](agentic/ingest/claims_cache.jsonl),
[embedding_cache.npz](agentic/ingest/embedding_cache.npz)), so a fresh clone builds the
same graph and vectors, byte for byte, offline. Only text that differs from what they hold
is sent to the LLM or embedded.

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `gemini` (the submitted runs: `gemini-4-hydrogen` through Google's OpenAI-compatible endpoint) or `groq` (`openai/gpt-oss-120b`, the documented fallback); one provider and model for both runs |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | the provider's key (`..._KEYS`: optional extra keys, rotated on rate limits) |
| `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_SEED`, `LLM_REASONING_EFFORT`, `LLM_MAX_OUTPUT_TOKENS` | one setting for every call (submitted: temperature 0, reasoning effort `low`, 8000 output tokens, since Gemini counts its thinking against them); a parameter the provider refuses is dropped and recorded in the run manifest (Gemini refuses `seed`) |
| `LLM_PRICE_INPUT_PER_M`, `LLM_PRICE_OUTPUT_PER_M` | list price used for `cost_usd` |
| `AGENT_EVIDENCE_CHARS`, `AGENT_RESULT_CHARS` | tool output carried into one model call (12000 / 7000; 24000 measured no better) |
| `GRADER_PROVIDER`, `GRADER_MODEL`, ... | the grader's settings, each falling back to `LLM_`: it stays on the model it was calibrated with |
| `TG_HOST`, `TG_PORT`, `TG_USERNAME`, `TG_PASSWORD`, `TG_GRAPH` | local TigerGraph |
| `TG_SECRET` | TigerGraph Cloud: set with `TG_HOST` = workspace URL |

## Running

```bash
./run.sh questions_public.jsonl runs/new/answers_public.jsonl
./run.sh questions_hidden.jsonl runs/new/answers_hidden.jsonl
.venv/bin/python -m agentic.eval.judge questions_public.jsonl runs/new/answers_public.jsonl   # public accuracy
.venv/bin/python ask.py "<a question>"     # one question, with a live trace
```

### Web page

A local page to ask questions and watch each step, and to read the submitted answers
(needs Node 18 or later to build):

```bash
(cd web && npm ci && npm run build)      # once
.venv/bin/python web/server.py           # then open http://localhost:8765
```

It listens on this computer only, answers one question at a time, and the API key stays in `.env`.
To host it for everyone, deploy the [Dockerfile](Dockerfile) with `GEMINI_API_KEY`, `TG_HOST` and
`TG_SECRET` (a TigerGraph Cloud workspace) set on the host, as a single instance
with at least half a CPU and 512 MB (Render's Starter plan: answers in 15–20 s once it has warmed up). It answers at most 60 questions a day (`WEB_DAILY_QUESTIONS`).

## Evaluation

```bash
./eval.sh questions_public.jsonl runs/eval/public 3     # run 3 times, grade, report
```

- **Grader** ([agentic/eval/grade.py](agentic/eval/grade.py)) scores fact by fact, as the brief does:
  - Status is decided in code.
  - For structured references, the LLM only *extracts* the answer into the reference's JSON
    shape, without seeing the reference. Code compares item by item and charges half a fact
    per wrong extra item.
  - Free-text references are split into atomic facts, written in advance by an AI assistant
    ([eval/public_meta.jsonl](eval/public_meta.jsonl)) that the LLM marks stated, absent or
    contradicted. Every number in a "stated" fact must appear in the answer.
- **Calibration**: the grader was checked against labels of every public answer, written
  by an AI assistant and not yet reviewed by a person
  ([eval/calibration_public.jsonl](eval/calibration_public.jsonl)).
- **Development questions**: besides the public 50, about 120 questions written by an AI assistant
  or generated from the corpus were used during development. They are in earlier commits, not in this
  version. Failures on both were studied and fixed, so scores on them are optimistic for new
  questions.
- **Model**, chosen on the public set and a 69-question development set (one run each, so a point or
  two is noise). The Gemini rows ran the same code; the Groq row ran a slightly earlier version:

  | | Public | Development |
  |---|---|---|
  | Groq `openai/gpt-oss-120b` | 90.0 | 90.8 |
  | `gemini-3.8-flash` | 90.3 | not run |
  | `gemini-3.1-pro-preview` | 93.5 | 92.3 |
  | **`gemini-4-hydrogen`** | **95.4** | **95.0** |

  Low reasoning effort scored about the same as medium with a third fewer tokens.

None of `eval/` is read by the agent.

Write to a new folder, as above, not to `submission/`: that holds the submitted answers, and
a run never adds to answers another version of the code made.

`run.sh` writes the answers, `logs/tigergraph_query_log_<set>.jsonl` (every
TigerGraph call with the run id, question id, step number and timestamp its trace
step records), `logs/run_<set>.json` (settings, git commit, whether any code was
uncommitted, the questions file's hash) and `metrics.json`, all next to the
answers file. It resumes if interrupted, but only with the same code, settings and questions.

### Release and reproduction

```bash
./run.sh questions_public.jsonl runs/new/answers_public.jsonl --release   # refuses uncommitted code
./run.sh questions_hidden.jsonl runs/new/answers_hidden.jsonl --release
.venv/bin/python -m agentic.eval.judge questions_public.jsonl runs/new/answers_public.jsonl
.venv/bin/python -m agentic.eval.validate submission/ --tag <tag>   # every rule of the brief
.venv/bin/python -m agentic.eval.results submission/                # README results from metrics.json
.venv/bin/python -m agentic.eval.reproduce submission/answers_hidden.jsonl --random 5
```

- **`--release`** refuses to run with uncommitted code or on part of a set, so the
  commit a run records is the code that produced its answers.
- The submitted Cloud runs include the timestamped client request logs in
  `submission/logs/tigergraph_query_log_<set>.jsonl`. On a local TigerGraph
  container, `python -m agentic.tg.server_log runs/new/` can also capture the
  server's RESTPP log.
- **validate** checks a submission against the brief: one answer per question, every
  field filled, trace steps complete, tokens that add up, step times against latency,
  every TigerGraph step in the query log (and no stray log lines), citations that are
  corpus documents, committed code, the same commit and settings for both sets,
  `metrics.json` recomputed from the answers, graph counts, and with `--tag` that the
  tag holds the recorded code. No TigerGraph or LLM call.
- **reproduce** answers submitted questions again and compares status, answer text,
  citations and the sequence of TigerGraph calls with their parameters, the check the
  judges make live.

## Results

<!-- results:start -->
From [submission/metrics.json](submission/metrics.json), generated by `python -m agentic.eval.results submission/`.

| | Public | Hidden |
|---|---|---|
| Questions | 50 | 50 |
| Accuracy (public: self-graded; hidden: scored by the organisers) | 99.5% | — |
| Answered / partial / not in corpus | 44 / 2 / 4 | 42 / 2 / 6 |
| Answers with a TigerGraph step | 50 | 50 |
| Tokens per question | 10,100 | 9,982 |
| Latency avg / p50 / p95 | 10.8 / 10.0 / 17.1 s | 10.7 / 9.8 / 16.9 s |
| LLM calls / TigerGraph queries per question | 3.08 / 3.56 | 3.02 / 3.6 |
| Trace steps per question | 7.84 | 7.84 |
| Run time (sum of latencies) | 541 s | 534 s |
| Cost | $1.0303 ($0.02061 per question) | $1.0419 ($0.02084 per question) |

Public set, apart from accuracy: the status matches the key on 50 of 50 questions; 98% of the key's documents are cited, and 95% of cited documents are in the key (averages per question).
Public accuracy: Fact-by-fact grader (agentic/eval/grade.py). Status in code: a not_in_corpus reference scores 1 only if the system declined, and declining an answerable question scores 0. Structured references: the LLM (gpt-oss-120b, temperature 0) only extracts the answer into the reference's JSON shape without seeing the reference; code compares item by item. Free-text references: atomic facts written in advance by an AI assistant (eval/public_meta.jsonl), each marked stated/absent/contradicted by the LLM, with every number in a stated fact required to appear in the answer. score = max(0, (correct - 0.5 x wrong extra items) / facts). Calibrated against labels written by an AI assistant, not yet reviewed by a person (eval/calibration_public.jsonl).
Cost at gemini-4-hydrogen list price: $1.5 / $7.5 per million input / output tokens.
<!-- results:end -->

Five hidden questions were replayed against TigerGraph Cloud after this run. All five
kept the same status; four kept the same citations. Wording varied on four answers
(75–99% word overlap), and two used exactly the same graph call sequence. This is a
spot check of live repeatability, not a hidden accuracy measurement.

## Tests

```bash
.venv/bin/python -m pytest     # ingestion rules, answer check, metrics; no network
.venv/bin/ruff check .
```

## Repository

```
agentic/ingest/   corpus -> graph (parse.py, build_graph.py), chunks/vectors (vectors.py),
                  claims layer (authority.py, claims.py + claims_cache.jsonl, evidence.py)
agentic/tg/       schema.gsql, schema_claims.gsql, queries.gsql, client.py (query log), server_log.py, load.py, wait.py
agentic/agent/    tools.py, prompt.py, agent.py (loop + answer check), trace.py
agentic/eval/     metrics.py (metrics.json), judge.py + grade.py (fact-by-fact grader), calibrate.py,
                  report.py, validate.py (submission vs the brief), reproduce.py, results.py
agentic/run.py    the batch runner behind run.sh
ask.py            one question with a live trace
eval/             the grader's data: public-answer facts, calibration labels, country codes
docs/             ARCHITECTURE.md (the design in detail)
submission/       the answers, metrics, logs and graph counts
web/              the local web page (React) and its server
```

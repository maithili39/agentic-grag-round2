# Agentic GraphRAG on TigerGraph — Round 2

An agent that answers questions over a 3,530-document corpus by planning its own
TigerGraph queries, weighing sources that disagree, and saying plainly what the
corpus cannot establish. Every answer comes with its citations and a full trace:
each LLM call with its tokens, each TigerGraph query with its parameters, rows and
time.

```
./build.sh corpus.jsonl
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
```

Results: see [Results](#results). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Architecture

```
corpus.jsonl ──► build_graph.py ────────► typed property graph ──┐
                 (rules over each          14 vertex types,       │
                  document's structure)    22 edge types          │
             ├──► claims.py, evidence.py ► 218 claims, resolved:  ├─► TigerGraph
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
| `text_search` | exact words across all text |
| `semantic_search` | TigerGraph vector search |
| `source_records` | LA 2028 source records: all records about an event or athlete, or found by words and date, oldest first |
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
4. **Stop** — when the evidence answers the question; at most five LLM calls (plus up to four retries of a rejected generation, tokens counted), the last must answer; an answer before any query is refused. The answer names each disagreeing source and why it differs (`SOURCES`, appended to the answer).
5. **Status check** — every answered or partial draft gets one small model call (about 550 tokens) on what the draft gives: the value asked for, a definite yes/no, part of it, or nothing established; code sets `not_in_corpus` or `partial` from that (`status_check` step).
6. **Answer check** — a deterministic step keeps only citations a tool returned and refuses "answered" with no evidence.

The prompt carries general rules of evidence from the brief (official decisions
outrank provisional and unofficial reports; later publication of old data does not
win; apply effective times; keep registrations, starters and estimates apart;
missing evidence is not evidence of absence). It names no event, athlete or answer.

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
./run.sh questions_public.jsonl submission/answers_public.jsonl
./run.sh questions_hidden.jsonl submission/answers_hidden.jsonl
.venv/bin/python -m agentic.eval.judge questions_public.jsonl submission/answers_public.jsonl   # public accuracy
.venv/bin/python ask.py "Which nation won the most rowing golds at the 2024 Summer Olympics?"     # live trace
```

## Evaluation

```bash
./eval.sh questions_public.jsonl runs/eval/public 3     # run 3 times, grade, report
./eval.sh eval/dev_questions.jsonl runs/eval/dev 3      # the development set
```

- **Grader** ([agentic/eval/grade.py](agentic/eval/grade.py)) scores fact by fact, as the brief does:
  - Status is decided in code.
  - For structured references, the LLM only *extracts* the answer into the reference's JSON
    shape, without seeing the reference. Code compares item by item and charges half a fact
    per wrong extra item.
  - Free-text references are split into hand-written atomic facts that the LLM marks stated,
    absent or contradicted. Every number in a "stated" fact must appear in the answer.
- **Calibration**: the grader is checked against hand labels of every public answer
  ([eval/calibration_public.jsonl](eval/calibration_public.jsonl)):
  `python -m agentic.eval.calibrate <judge_public.jsonl>`.
- **Blind set** ([eval/blind_questions.jsonl](eval/blind_questions.jsonl), built by
  [eval/make_blind.py](eval/make_blind.py)): 29 questions generated from what the corpus does
  *not* contain (11 not-in-corpus, 6 partial) with controls built the same way (12 answered),
  each absence checked against the document's whole text. It is not an unseen test any more:
  the rule that an unstated figure is not recorded was written after seeing which kind of
  question failed on it, and two labels were corrected after the system disagreed with them.
- **Dev set** ([eval/dev_questions.jsonl](eval/dev_questions.jsonl), built by
  [eval/make_dev.py](eval/make_dev.py)): 62 questions across all ten styles.
  - Hand-written: source conflicts, "why", partial and not-in-corpus questions, from the documents.
  - Generated: the structured styles, from the graph, skipping ties and gaps.
  - Failures on it and on the public 50 were studied and fixed, so scores on both are
    optimistic for new questions. Questions close to a hidden one are left out.
- **Model and settings**, each chosen on the public and the then 69-question dev set with the
  same code (one run each, so a point or two is noise):

  | | Public | Dev |
  |---|---|---|
  | Groq `openai/gpt-oss-120b` | 90.0 | 90.8 |
  | `gemini-3.8-flash` | 90.3 | not run |
  | `gemini-3.1-pro-preview` | 93.5 | 92.3 |
  | **`gemini-4-hydrogen`** | **95.4** | **95.0** |

  Reasoning effort low scored about the same as medium with a third fewer tokens; 24,000
  characters of evidence scored about the same as 12,000 and cost more.
- **Report** ([agentic/eval/report.py](agentic/eval/report.py)) covers:
  - accuracy by style, and expected vs returned status;
  - citation precision and recall, and retrieval recall (did a tool ever return the reference
    document? Each answer lists `evidence_doc_ids`);
  - failure tags, run-to-run stability and cost.

None of `eval/` is read by the agent.

`run.sh` writes the answers, `logs/tigergraph_query_log_<set>.jsonl` (every
TigerGraph call with the run id, question id, step number and timestamp its trace
step records), `logs/run_<set>.json` (settings, git commit, whether any code was
uncommitted, the questions file's hash) and `metrics.json`, all next to the
answers file. It resumes if interrupted.

### Release and reproduction

```bash
./run.sh questions_public.jsonl submission/answers_public.jsonl --release   # refuses uncommitted code
./run.sh questions_hidden.jsonl submission/answers_hidden.jsonl --release
.venv/bin/python -m agentic.tg.server_log submission/              # TigerGraph's own RESTPP log of the runs
.venv/bin/python -m agentic.eval.judge questions_public.jsonl submission/answers_public.jsonl
.venv/bin/python -m agentic.eval.validate submission/ --tag <tag>   # every rule of the brief
.venv/bin/python -m agentic.eval.results submission/                # README results from metrics.json
.venv/bin/python -m agentic.eval.reproduce submission/answers_hidden.jsonl --random 5
```

- **`--release`** refuses to run with uncommitted code or on part of a set, so the
  commit a run records is the code that produced its answers.
- **server_log** copies, from the TigerGraph container's RESTPP log, the query
  requests made during each run to `logs/tigergraph_restpp_<set>.log`, and reports how
  many of the client-logged calls it finds there (the same query within two seconds):
  TigerGraph's own record beside ours.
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
| Accuracy (public: self-graded; hidden: scored by the organisers) | 98.5% | — |
| Answered / partial / not in corpus | 45 / 1 / 4 | 42 / 2 / 6 |
| Answers with a TigerGraph step | 50 | 50 |
| Tokens per question | 9,686 | 9,913 |
| Latency avg / p50 / p95 | 11.6 / 10.8 / 17.3 s | 9.6 / 9.0 / 12.5 s |
| LLM calls / TigerGraph queries per question | 3.06 / 3.46 | 3.04 / 3.78 |
| Trace steps per question | 7.66 | 8.08 |
| Run time (sum of latencies) | 578 s | 480 s |
| Cost | $0.9918 ($0.01984 per question) | $1.0274 ($0.02055 per question) |

Public accuracy: Fact-by-fact grader (agentic/eval/grade.py). Status in code: a not_in_corpus reference scores 1 only if the system declined, and declining an answerable question scores 0. Structured references: the LLM (gpt-oss-120b, temperature 0) only extracts the answer into the reference's JSON shape without seeing the reference; code compares item by item. Free-text references: hand-written atomic facts (eval/public_meta.jsonl), each marked stated/absent/contradicted by the LLM, with every number in a stated fact required to appear in the answer. score = max(0, (correct - 0.5 x wrong extra items) / facts). Calibrated against hand labels in eval/calibration_public.jsonl.
Cost at gemini-4-hydrogen list price: $1.5 / $7.5 per million input / output tokens.
<!-- results:end -->

## Tests

```bash
.venv/bin/python -m pytest     # ingestion rules, answer check, metrics; no network
.venv/bin/ruff check .
```

## Repository

```
agentic/ingest/   corpus -> graph (parse.py, build_graph.py), chunks/vectors (vectors.py),
                  claims layer (authority.py, claims.py + claims_cache.jsonl, evidence.py)
agentic/tg/       schema.gsql, schema_claims.gsql, queries.gsql, client.py (query log), load.py, wait.py
agentic/agent/    tools.py, prompt.py, agent.py (loop + answer check), trace.py
agentic/eval/     metrics.py (metrics.json), judge.py + grade.py (fact-by-fact grader), calibrate.py,
                  report.py, validate.py (submission vs the brief), reproduce.py, results.py
agentic/run.py    the batch runner behind run.sh
ask.py            one question with a live trace
eval/             dev set and its generator, public-answer metadata, grader calibration, baselines
docs/             ARCHITECTURE.md (design), DEMO.md (the judging-call runbook)
```

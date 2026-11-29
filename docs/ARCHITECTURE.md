# Architecture

Round 2 of the TigerGraph Agentic GraphRAG Hackathon. One system: an agent that
plans its own TigerGraph queries, weighs sources that disagree, and says what the
corpus cannot establish. This document is the design; the README has the
commands and the results.

```
corpus.jsonl ──► build_graph.py ──► vertices/edges.jsonl ─┐
   (3,530 docs)   deterministic,     (12 vertex types,     │
                  no LLM             17 edge types)        ├─► load.py ──► TigerGraph
             └──► vectors.py ──────► chunks + embeddings ──┘    schema, 14 installed
                  local ONNX model   (22,720 × 384)              GSQL queries, data

question ──► Agent ──plan──► tool calls ──► installed queries on TigerGraph ──► rows
               ▲                                                               │
               └──────────── evaluate: more calls, or the final answer ◄───────┘
                                       │
                                       ▼
             answer check (citations, status) ──► answer + trace + query log
```

## 1. Documents become graph data

Ingestion is rule-based and deterministic (`agentic/ingest/`). Every rule reads
the document's own structure: infobox fields, the title pattern, result tables,
and the `Source:` / `Published:` header of LA 2028 source records. Nothing is
imputed: an absent field stays absent (`-1` / `""` in TigerGraph, excluded by
every query), so "events with a nations figure" is a real count and an answer
can say a figure is missing.

| Document kind | Count | Becomes |
|---|---:|---|
| Olympic event article | 2,727 | `Event` → `Games`, `Sport`, `Venue`, `EventSeries`; `MEDAL` → `Athlete`; `WON_BY_NATION` → `Nation`; `PLACED` → `Athlete` (result tables) |
| Film article | 546 | `Film`; `DIRECTED_BY` / `STARRING` → `Person` |
| Officeholder article | 73 | one `OfficeTerm` per office block; `HELD_TERM` from the holder; `TERM_PREDECESSOR` / `TERM_SUCCESSOR` → `Person` |
| Other person article | 79 | `Person` with its infobox |
| LA 2028 source record | 39 | `SourceRecord`; `ABOUT` → `Event`; `MENTIONS` → `Athlete` |
| Every document | 3,530 | `Doc` → `Chunk` (text + `emb` vector) |

Details that matter for answers:

- **EventSeries** links the same event across Games (`Judo, Summer, men +100 kg`),
  keyed by the folded title words with units unified ("50-metre" = "50 metres",
  "10 m" = "10 metre"). "The same event at more than one Games" and "nations at
  each edition" become two-hop queries.
- **Second medals.** Paris 2024 articles write `bronzeNOC2`, LA 2028 ones
  `bronze2NOC`; both are read. Medal edges carry a `DISCRIMINATOR` so a nation
  holding gold and bronze in one event keeps both edges.
- **Team cells** concatenate names without a separator ("Rudolf DombiRoland
  Kökény"); they are split at lower→upper case joins, except after surname
  prefixes (Mac, Mc, O', van…). Each medal edge records the team size.
- **Office blocks.** Infoboxes number their offices (`term_start2`, …). A block
  with no office title continues the office named above it (a second,
  non-consecutive term) and is marked `office_stated = false`. Term lengths are
  computed from the parsed dates at ingestion. People are keyed by article title,
  which is how other articles refer to them, and indexed under the infobox name too.
- **Source records** are linked to the events they name, by whole-word event name
  ("men's sabre" never matches inside "women's sabre"); a generic name ("Women's
  individual") needs the sport or venue named too. A record that names no event
  but names a medallist is linked to that medallist's events. Each `ABOUT` edge
  records which rule made it. The publisher line gives an `is_signed` flag
  (signed / certified / certificate / binding) as a hint; weighing evidence is
  left to the agent.
- **Text and vectors.** Every document is cut into 400-token chunks (60 overlap),
  embedded locally with `BAAI/bge-small-en-v1.5` (no API key), and stored as
  `Chunk` vertices with a 384-dimension `emb` vector attribute in TigerGraph's
  native vector index. A folded copy of the text supports exact keyword search.

## 2. TigerGraph is the only path to data

`agentic/tg/queries.gsql` holds 14 installed queries. The agent never reads the
corpus file: every fact in an answer arrives through one of these queries.

| Query | What it does |
|---|---|
| `find_events` | Filter events by sport, season, years, event-name words, NOC; sort by nations or competitors with max/min computed in the query |
| `medal_table` | Medals grouped per nation (`WON_BY_NATION`) or per athlete (`MEDAL`), counted as sets of event keys |
| `repeat_medalists` | Athletes with the same medal in the same `EventSeries` at N+ Games |
| `event_history` | Every edition of an event series, with max/min nations per series |
| `athlete_medals` | An athlete's medal and result-table edges |
| `games_step` | Walk `NEXT_EDITION` between Games |
| `doc_chunks` | A document's chunks in order |
| `text_search` | Chunks containing every term |
| `vector_search` | `vectorSearch()` over `Chunk.emb`, optionally restricted to one document kind |
| `sources` | Source records by event (`ABOUT`), athlete (`MENTIONS`), words and publication date |
| `find_films` | Films by title, director or actor, with gross/budget ratios computed in the query |
| `person_info` | A person's infobox and filmography |
| `office_terms` | A person's terms plus the same office's terms held by their predecessors and successors, with total days summed |
| `vocabulary` | Sport names and Games editions, read once at start-up for the prompt |

Name matching is whole-word: `words` attributes hold folded words padded with
spaces (`" men 100 metre "`) and the queries test `LIKE "% men %"`.

## 3. The agent's tools

`agentic/agent/tools.py` wraps the queries as 13 tools. A tool normalises its
arguments (folded words; the sport checked against the graph's own sport list),
runs its queries as numbered trace steps, and renders rows compactly with every
document id in `[brackets]` so the model can cite exactly what it saw.

`find_events`, `medal_table`, `repeat_winners`, `event_history`,
`athlete_medals`, `games_step`, `read_document`, `text_search`,
`semantic_search`, `source_records`, `find_films`, `person_info`, `office_terms`.

None of them knows a question type. There is no "answer the trend question"
function; there is `event_history`, and the model decides when a question is
about a trend. Counting, grouping, sorting and extremes happen in GSQL; the
model reads results, it does not compute them.

Lookups that come back empty say what does exist: an empty `find_events` lists
the events in that sport and Games, and an `event_history` with no exact name
lists the closest names without their data, so a near miss cannot be mistaken
for the event asked about and "not in the corpus" rests on evidence.

## 4. How the agent decides what to do next

`agentic/agent/agent.py`, one system prompt (`agentic/agent/prompt.py`) for every turn:

1. **Plan.** The model reads the question and requests every tool call it expects
   to need, in one JSON reply (up to five calls, run together).
2. **Act.** Each call runs its installed queries on TigerGraph; each query is a
   trace step and a query-log line.
3. **Evaluate.** The model reads the results and either requests more calls (a
   retry with other words, a document to read, the sources behind a result) or
   writes the final answer: status, answer, explanation, citations.
4. **Stop.** The model stops when the evidence answers the question. A hard cap
   of five model calls bounds cost (plus up to four retries of a generation the
   provider rejected, whose tokens are counted); the last turn must answer. An answer written
   before any query is refused and sent back.
5. **Check.** A deterministic, question-agnostic step keeps only citations some
   tool returned, and turns an "answered" with no evidence at all into
   `not_in_corpus`. It is recorded as the `answer_check` trace step.

The prompt carries general rules of evidence taken from the brief's challenges:
official decisions outrank provisional displays and unofficial reports; later
publication of older data does not win; apply stated effective times and
supersessions; keep registrations, starters, badges and estimates apart; missing
evidence is not evidence of absence. It names no event, athlete or answer.

## 5. Traces, logs and metrics

- Every step is appended as it happens (`agentic/agent/trace.py`): LLM steps
  carry billed input/output tokens; TigerGraph steps carry the installed query
  name, parameters, rows returned, time and an ISO timestamp.
- `agentic/tg/client.py` writes the TigerGraph query log from the same call that
  produces the trace step, with the run id, question id and step number, so the
  two cannot disagree.
- `metrics.json` is computed from the answer files only (plus the judge file for
  public accuracy); its definitions are written into it.

## 6. Settings

One model for every call: Groq `openai/gpt-oss-120b`, temperature 0, fixed seed,
JSON output. The same code and settings produce both answer files.

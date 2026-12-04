# Architecture

Round 2 of the TigerGraph Agentic GraphRAG Hackathon. One system: an agent that
plans its own TigerGraph queries, weighs sources that disagree, and says what the
corpus cannot establish. This document is the design; the README has the
commands and the results.

```
corpus.jsonl ──► build_graph.py ───────► vertices/edges.jsonl ──┐
   (3,530 docs)   rules over each          14 vertex types,      │
                  document's structure     22 edge types         │
             ├──► claims.py + evidence.py ► Claim vertices,      ├─► load.py ──► TigerGraph
             │    facts of source records,  SUPERSEDES/REPEATS/  │    schema, 15 installed
             │    cached LLM extraction     CONFIRMS edges       │    GSQL queries, data,
             └──► vectors.py ───────────► 22,690 chunks × 384 ──┘    vector index
                  local ONNX model

question ──► plan ──► query_graph(tool calls) ──► installed queries on TigerGraph ──► rows
               ▲                                                                      │
               └────────── evaluate: more calls, or the final answer ◄────────────────┘
                                       │
                                       ▼
             answer check (citations, status) ──► answer + trace + query log
```

## 1. Documents become graph data

Ingestion (`agentic/ingest/`) is rule-based. Every rule reads the document's own
structure: infobox fields, the title pattern, result tables, and the `Source:` /
`Published:` header of LA 2028 source records. Nothing is imputed: an absent
field stays absent (`-1` / `""` in TigerGraph, excluded by every query), so
"events with a nations figure" is a real count and an answer can say a figure is
missing. The one LLM step, extracting the claims of source records (section 2), runs
once and is committed, so a rebuild is deterministic and makes no LLM call.

| Document kind | Count | Becomes |
|---|---:|---|
| Olympic event article | 2,727 | `Event` → `Games`, `Sport`, `Venue`, `EventSeries`; `MEDAL` → `Athlete`; `WON_BY_NATION` → `Nation`; `PLACED` → `Athlete` (result tables) |
| Film article | 546 | `Film`; `DIRECTED_BY` / `STARRING` → `Person` |
| Officeholder article | 73 | one `OfficeTerm` per office block; `HELD_TERM` from the holder; `TERM_PREDECESSOR` / `TERM_SUCCESSOR` → `Person` |
| Other person article | 79 | `Person` with its infobox |
| LA 2028 source record | 39 | `SourceRecord`; `ABOUT` → `Event`; `MENTIONS` → `Athlete`; `ASSERTS` → `Claim` |
| Every document | 3,530 | `Doc` → `Chunk` (text + `emb` vector) |

Details that matter for answers:

- **EventSeries** links the same event across Games (`Judo, Summer, men +100 kg`),
  keyed by the folded event-name words with units unified ("50-metre" = "50
  metres", "10 m" = "10 metre"). "The same event at more than one Games" and
  "nations at each edition" become two-hop queries. Older titles omit a gender
  that later ones carry ("Light flyweight" 1988-2004, "Men's light flyweight"
  2012-2016): the gender comes from the articles themselves (infobox `event`
  field, opening sentence), and a group of articles sharing an ungendered title
  takes it only when all that state one agree ("Finn" was open in some Games
  and men's in others, so it stays as it is). 14 series merge; none splits.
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
  ("men's sabre" never matches inside "women's sabre"). A generic name ("Women's
  individual") needs the sport or venue named too, and a distinctive sport word
  separates events that share a name and a venue. A record naming no event is
  linked through a medallist it names (with the sport and the surname). All 39
  records are linked; each `ABOUT` edge records which rule made it.
- **Text and vectors.** Every document is cut into 400-token chunks (60 overlap),
  embedded locally with `BAAI/bge-small-en-v1.5` (no API key), and stored as
  `Chunk` vertices with a 384-dimension `emb` vector attribute in TigerGraph's
  native vector index. The synthetic-data notice is left out of embedded and
  searched text (it was most of a short record's vector), and publication dates
  are also written out ("28 July 2028") so a question's wording finds them. A
  folded copy of the text supports whole-word search.

## 2. Claims and source authority

The source records disagree, and none says so about itself: a provisional
scoreboard, a signed jury decision, a blog that copies the scoreboard after the
decision. Rather than leave every question to re-derive which source wins, the
rules of evidence run once, in the graph, and every question reads the result.

- **Authority** (`authority.py`). Each record gets a tier from a fixed vocabulary
  of source *types*, read from its publisher first, then its title and opening:

  | Tier | Source type |
  |---|---|
  | 5 | decision: signed, certified or binding acts, juries, registers, notices; and the event article's final result |
  | 4 | official record: timing data, registrations, schedules, logs, operations |
  | 3 | media channels |
  | 2 | provisional: drafts, boards marked provisional, preliminary data, open reviews |
  | 1 | unofficial: blogs, fans, aggregators, newsletters, headlines, tourism sites, automated messages |

  A claim's own qualifier ("approx.", "projected", "could not be verified") caps
  its tier. The vocabulary names kinds of source, never a record, event or athlete,
  so a new record of a known kind gets the right tier.
- **Claims** (`claims.py`). Each record's facts are extracted once, at build time,
  by the LLM with a fixed attribute vocabulary: an athlete's place, a medal count,
  venue, scheduled and actual start, competitors, registered entries, nations,
  badges, an incident and its duration, a timing, eligibility, nationality, the
  nation a result is credited to. Every claim must quote the record: its quote must
  be the record's own words (one passage, or up to three in order, which is how
  one item of a list is quoted), and its number or time must appear in the quote.
  A claim that fails is dropped and reported. Extractions are cached in
  `claims_cache.jsonl`, keyed by the record's text and the prompt version. Event
  articles add their infobox facts as final-record claims, in code.
- **Resolution** (`evidence.py`). Claims are grouped by fact (event, attribute,
  subject). In each group the highest tier wins, and among equals the one effective
  last. An official "not recorded" makes the fact *not established*; a fact only
  provisional or unofficial sources state is *unconfirmed*. Every other claim gets
  the reasons it differs: lower authority; superseded; published after the decision
  took effect (later publication is not authority); replaced (a record says what
  it replaces); repeats an earlier record's value; a different population
  (entries registered, not athletes who competed). `as_of` resolves with only what was
  published, and in effect, at a given time.
- **In TigerGraph**: `Claim` vertices (206), `ASSERTS` from the record or article,
  `CLAIM_OF` to the event, and `SUPERSEDES` (with its reason), `REPEATS` and
  `CONFIRMS` between claims. The `event_claims` query returns an event's claims
  and their edges; the `evidence` tool resolves them and shows each fact's accepted
  value with the reason every other source differs.

## 3. TigerGraph is the only path to data

`agentic/tg/queries.gsql` holds 15 installed queries. The agent never reads the
corpus file: every fact in an answer arrives through one of these queries.

| Query | What it does |
|---|---|
| `find_events` | Filter events by sport, season, years, event-name words, NOC; sort by nations or competitors with max/min computed in the query; the source records linked to each event (`ABOUT`) |
| `medal_table` | Medals grouped per nation (`WON_BY_NATION`) or per athlete (`MEDAL`), counted as sets of event keys |
| `repeat_medalists` | Athletes with the same medal in the same `EventSeries` at N+ Games |
| `event_history` | Every edition of an event series, with max/min nations per series |
| `athlete_medals` | An athlete's medal and result-table edges, and the source records that mention them |
| `games_step` | Walk `NEXT_EDITION` between Games |
| `doc_chunks` | A document's chunks in order, and the records linked to its event |
| `text_search` | Chunks ranked by how many of the words they contain (whole words) |
| `vector_search` | `vectorSearch()` over `Chunk.emb`, optionally restricted to one document kind |
| `sources` | Every source record about an event (`ABOUT`) or naming an athlete (`MENTIONS`); words and a publication date mark matches |
| `event_claims` | An event's claims with their `SUPERSEDES` / `REPEATS` / `CONFIRMS` edges |
| `find_films` | Films by title, director or actor, with gross/budget ratios computed in the query |
| `person_info` | A person's infobox and filmography |
| `office_terms` | A person's terms plus the same office's terms held by their predecessors and successors, with total days summed |
| `vocabulary` | Sport names and Games editions, read once at start-up for the prompt |

Name matching is whole-word: `words` attributes hold folded words padded with
spaces (`" men 100 metre "`) and the queries test `LIKE "% men %"`.

## 4. The agent's tools

`agentic/agent/tools.py` wraps the queries as 14 tools. A tool normalises its
arguments (folded words; the sport checked against the graph's own sport list),
runs its queries as numbered trace steps, and renders rows compactly with every
document id in `[brackets]` so the model can cite exactly what it saw.

`find_events`, `medal_table`, `repeat_winners`, `event_history`,
`athlete_medals`, `games_step`, `read_document`, `text_search`,
`semantic_search`, `source_records`, `evidence`, `find_films`, `person_info`,
`office_terms`.

None of them knows a question type. There is no "answer the trend question"
function; there is `event_history`, and the model decides when a question is
about a trend. Counting, grouping, sorting and extremes happen in GSQL; the
model reads results, it does not compute them.

- **Hybrid text search.** `text_search` fuses the whole-word ranking with
  TigerGraph vector search by reciprocal rank, so a paraphrase still finds the
  passage; a kind filter with no passage holding every word is widened to all kinds.
  When at most ten documents hold every word, all of them are shown, so a rare name is
  never crowded out by passages that are only similar.
- **Linked evidence travels with results.** A single event or athlete result shows
  the source records linked to it in the graph, in full (oldest first, citable),
  so a record about an event is never invisible to a question about that event.
  For an LA 2028 event, `find_events` (one event), `read_document` and
  `source_records` also carry its *Resolved evidence*: each fact its sources
  dispute or no record establishes, with the accepted value and why every other
  claim differs (for an athlete, the facts about that athlete). A search by athlete also
  returns the event's other records: one can bear on a result without naming the athlete.
- **Year filters say what they left out**, so a history cut to some years is never read
  as the whole one.
- **Arguments as meant.** A call whose arguments the model nested inside one of them
  (`event={"event": ..., "sport": ..., "year": ...}`) is unpacked rather than
  matched literally, which found nothing and read as "not in the corpus".
- **Empty lookups say what does exist**: an empty `find_events` lists the events in
  that sport and Games, and an `event_history` with no exact name lists the closest
  names without their data, so a near miss cannot be mistaken for the event asked
  about and "not in the corpus" rests on evidence.

## 5. How the agent decides what to do next

`agentic/agent/agent.py`, one system prompt (`agentic/agent/prompt.py`) for every turn:

1. **Plan.** The model reads the question and calls the `query_graph` function with
   every tool call it expects to need (up to five, run together).
2. **Act.** Each call runs its installed queries on TigerGraph; each query is a
   trace step and a query-log line.
3. **Evaluate.** The model reads the results and either calls `query_graph` again
   (a retry with other words, a document to read, the sources or the evidence behind
   a result) or replies with the final answer as labelled text: status, answer,
   explanation, citations.
4. **Stop.** The model stops when the evidence answers the question. A hard cap of
   five model calls, before the status check, bounds cost (plus up to four retries of a generation the
   provider rejected, whose tokens are counted); on the last turn no function is
   offered, so it must answer. An answer written before any query is refused.
   A call identical to an earlier one in the same question is answered from that
   result (a `repeat_call` step) rather than queried again. The final answer
   names each source that disagrees and why (`SOURCES`, appended to the answer).
   For an uncertain event, it covers each materially different account and labels
   its verification state; the answer cites each account's original record when shown.
5. **Status check.** The model sometimes writes the right content under the wrong
   status: it says a figure is not recorded, and marks the question answered. Every answered or partial draft gets one small
   model call that judges only what the draft says: it gives the value asked for,
   a definite yes/no about what a source shows, part of what was asked (which the
   draft itself must say is missing: the check never judges completeness from its
   own knowledge), or nothing established. Known reports with an unconfirmed
   event or measurement are partial when the question asks for both. A figure the model worked out itself because
   no document states it counts as nothing established. Code sets `not_in_corpus` (keeping the draft in
   the explanation as what the corpus contains) or `partial`. A `status_check` step.
6. **Answer check.** A deterministic, question-agnostic step keeps only citations
   of documents the model was shown (a document cut from a long result does not count).
   An answer citing none is asked for its documents once; without any it is not kept. It
   is recorded as the `answer_check` trace step. An attempt that ends without a readable
   answer is started again once and then stops the run, and so does an unreachable
   TigerGraph: neither says anything about the corpus.

The prompt carries general rules of evidence taken from the brief's challenges:
official decisions outrank provisional displays and unofficial reports; later
publication of older data does not win; apply stated effective times and
supersessions; keep registrations, starters, badges and estimates apart; missing
evidence is not evidence of absence. The `evidence` tool applies the same rules
per fact, so the model's job is to read the resolution and explain it. The prompt
names no event, athlete, document or answer.

## 6. Traces, logs, metrics and the release checks

- Every step is appended as it happens (`agentic/agent/trace.py`): LLM steps
  carry billed input/output tokens; TigerGraph steps carry the installed query
  name, parameters, rows returned, time and an ISO timestamp.
- `agentic/tg/client.py` writes the TigerGraph query log from the same call that
  produces the trace step, with the run id, question id and step number, so the
  two cannot disagree.
- `metrics.json` is computed from the answer files, the prices each run recorded, and the
  judge file for public accuracy; its definitions are written into it.
- Each run records its git commit, whether any code was uncommitted, the settings
  and the questions file's hash; `--release` refuses uncommitted code and partial
  sets, so the recorded commit is the code that produced the answers.
- For a local container, `agentic/tg/server_log.py` can copy TigerGraph's RESTPP
  log. The submitted Cloud runs use the matching timestamped client request logs.
- `agentic/eval/validate.py` checks a submission against every rule of the brief
  without calling TigerGraph or the LLM; `agentic/eval/reproduce.py` answers
  submitted questions again and compares status, answer, citations and the
  sequence of TigerGraph calls.

## 7. Settings

One provider and model for every call of both answer files (`LLM_PROVIDER`). The
submitted runs use Gemini `gemini-4-hydrogen` through Google's OpenAI-compatible
endpoint, temperature 0, reasoning effort low, 8,000 output tokens (Gemini counts
its thinking against the cap). Groq `openai/gpt-oss-120b` through its own client is
the documented fallback. A parameter the provider refuses is dropped and recorded
in the run manifest; Gemini refuses `seed`, so a repeated
question gets the same facts but not always the same words, citations or sequence of
graph queries. How the model was chosen is in the README's evaluation section.
Tool requests are function calls (`query_graph`); the final answer is labelled
plain text. Tool output per call is a setting (`AGENT_EVIDENCE_CHARS`, 12,000
characters). The grader has its own
settings (`GRADER_*`, falling back to `LLM_*`) so it stays on the model it was
calibrated with when the agent's model changes.

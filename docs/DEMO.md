# Judging-call runbook

What the judges will ask, in order, with the exact commands. Everything runs in
the WSL (Ubuntu) shell from the repository root, with TigerGraph in Docker.
Rehearse it once end to end before the call.

## 0. Before the call (10 minutes ahead)

```bash
docker start tg-round2                       # or: docker compose up -d
.venv/bin/python -m agentic.tg.wait          # waits until TigerGraph answers (about 2 minutes from cold)
cat submission/graph_counts.json             # the counts the graph was loaded with
git describe --tags                          # the submission tag; the tree should be clean
```

Have three terminals open: one for `ask.py`, one for `reproduce`, one with the
README and `docs/ARCHITECTURE.md`.

If the LLM provider rate-limits during the call, `ask.py` waits and retries on
its own (every key in `GROQ_API_KEYS` is used in turn); say so rather than restart.

## 1. Architecture (3 minutes)

Walk the README diagram, then one concrete thread through it:

1. **Documents become graph data** by rules over each document's own structure
   (infobox, title, result tables, source-record headers): `Event`, `Athlete`,
   `Nation`, `EventSeries`, `OfficeTerm`, `Film`, `SourceRecord`, `Chunk` with its
   vector. Nothing imputed.
2. **Claims layer**: each source record's facts become `Claim` vertices with the
   source's authority tier and an exact quote; `SUPERSEDES` / `REPEATS` / `CONFIRMS`
   edges record how claims about one fact relate. The rules of evidence run once, in
   the graph, not afresh in every answer.
3. **Agent**: plan → `query_graph` calls → 15 installed GSQL queries → evaluate →
   answer; at most five model calls. A repeated call is answered from its earlier
   result (`repeat_call`); a year filter the question never set is reported with
   what it left out. Then a small `status_check` call (does the draft give what was
   asked, part of it, or only say it is not recorded?) and a deterministic
   `answer_check` that keeps only citations a tool returned.
4. **Every number is checkable**: trace steps carry tokens or query, parameters and
   rows; each TigerGraph step is a line of the query log with the same timestamp;
   `metrics.json` is recomputed from the answers by `agentic.eval.validate`.

## 2. New questions, live (the judges choose)

```bash
.venv/bin/python ask.py "<the judge's question>"
```

`ask.py` prints each step as it happens: the plan, each TigerGraph query with its
parameters and row count, each model call with its tokens, then the answer,
status, citations and totals. Point out, as they appear:

- the installed query names and parameters (TigerGraph used while answering);
- for an LA 2028 question, the **Resolved evidence** block in the tool result:
  the accepted value, and why each other source differs;
- the status: `partial` names what is missing, `not_in_corpus` says what the
  corpus does contain; the `status_check` step shows the verdict that set it.

## 3. Reproduce submitted hidden answers (the judges choose the questions)

```bash
.venv/bin/python -m agentic.eval.reproduce submission/answers_hidden.jsonl r2-007 r2-031
```

It answers each question again and prints whether the status, answer text,
citations and the sequence of TigerGraph calls (with parameters) match the
submitted record, with both answers side by side when they differ. The model
runs at temperature 0 with a fixed seed: close to, but not exactly,
deterministic, so a reworded sentence with the same facts is possible; the
comparison shows exactly what differs.

To open the submitted trace of a question:

```bash
grep '"qid": "r2-007"' submission/answers_hidden.jsonl | python3 -m json.tool | less
grep '"qid": "r2-007"' submission/logs/tigergraph_query_log_hidden.jsonl
```

## 4. Repeatability checks (if asked)

```bash
.venv/bin/python -m agentic.eval.validate submission/ --tag <tag>   # every rule of the brief, no network
.venv/bin/python -m pytest                                          # ingestion, evidence, agent, release rules
./build.sh corpus.jsonl                                             # the one-command build
```

## 5. If something goes wrong

| Symptom | What to do |
|---|---|
| `TigerGraph is not up` | `docker start tg-round2`, then `agentic.tg.wait`; services take about 2 minutes |
| Rate-limit waits in the trace | Normal on the free tier: the step records `rate_limit_wait_ms`; let it run |
| `QuotaExhausted` | The day's tokens are used up on every key of the provider (`LLM_PROVIDER` in `.env`); add a key to its `..._API_KEYS`. Live questions may use another provider than the submission runs; say so, since the runs' manifest records theirs |
| A changed answer in `reproduce` | Show the comparison line: status and graph calls usually still match; explain temperature 0 is near-deterministic |

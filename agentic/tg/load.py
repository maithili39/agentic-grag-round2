"""Create the graph, install the queries and load everything into TigerGraph.

    python -m agentic.tg.load                 # idempotent: skips what is already done
    python -m agentic.tg.load --recreate      # drop the graph and start again
    python -m agentic.tg.load --reinstall     # reinstall queries after editing queries.gsql

Reads data/graph/*.jsonl (agentic/ingest/build_graph.py) and data/vectors/*
(agentic/ingest/vectors.py). Finishes by reading the vertex and edge counts back
from TigerGraph, failing if any differ from the files, and writing them to
submission/graph_counts.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from agentic.config import GRAPH_DIR, ROOT, VECTOR_DIR, TigerGraphSettings
from agentic.ingest.vectors import EMBEDDING_DIM
from agentic.text import fold
from agentic.tg.client import TG

HERE = Path(__file__).parent
SCHEMA_FILE = HERE / "schema.gsql"
CLAIMS_SCHEMA_FILE = HERE / "schema_claims.gsql"
QUERY_FILE = HERE / "queries.gsql"
COUNTS_FILE = ROOT / "submission" / "graph_counts.json"
BATCH = 500
VECTOR_BATCH = 40  # about 450 KB a request: each finishes well inside a gateway's time limit
# Batches sent at once: over a slow link to TigerGraph Cloud the wait per request, not the
# database, sets the pace. Vertices still all precede edges, and each batch is sent whole.
WORKERS = 6
ATTEMPTS = 5


def transient(exc: Exception) -> bool:
    """A request a gateway cut off or timed out, or a workspace still waking: the batch can
    be sent again."""
    code = getattr(getattr(exc, "response", None), "status_code", None)
    return (code in (499, 502, 503, 504) or str(exc)[:4] in ("499 ", "502 ", "503 ", "504 ")
            or isinstance(exc, (requests.ConnectionError, requests.Timeout)))


def send_all(send, batches: list, workers: int = WORKERS) -> None:
    """Every batch through send, several at a time. An upsert writes the same values however
    often it is sent, so a batch that meets a transient error is sent again; any other error,
    or a fifth failure, stops the load."""
    def with_retry(batch) -> None:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return send(batch)
            except Exception as exc:
                if attempt == ATTEMPTS or not transient(exc):
                    raise
                print(f"  {str(exc)[:40]}; sending the batch again", flush=True)
                time.sleep(10 * attempt)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(with_retry, batches):
            pass


def schema_types() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Attribute types per vertex and edge type, read from the schema files themselves."""
    text = re.sub(r"//[^\n]*", "", SCHEMA_FILE.read_text() + "\n" + CLAIMS_SCHEMA_FILE.read_text())
    vtypes: dict[str, dict[str, str]] = {}
    etypes: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"ADD (VERTEX|DIRECTED EDGE) (\w+) \(", text):
        depth, i = 1, m.end()
        while depth:  # the attribute list, with nested DISCRIMINATOR(...) parentheses
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        body = text[m.end():i - 1].replace("DISCRIMINATOR(", "").replace(")", "")
        attrs = {}
        for part in body.replace("\n", " ").split(","):
            a = re.match(r"\s*(?:PRIMARY_ID\s+)?(\w+)\s+(STRING|INT|BOOL|DOUBLE)\s*$", part)
            if a and a.group(1) != "id":
                attrs[a.group(1)] = a.group(2)
        (vtypes if m.group(1) == "VERTEX" else etypes)[m.group(2)] = attrs
    return vtypes, etypes


def defaults(attr_types: dict[str, str], row: dict) -> dict:
    """Upsert attributes with absence written as the sentinel the queries expect."""
    out = {}
    for attr, typ in attr_types.items():
        value = row.get(attr)
        if value is None:
            value = {"INT": -1, "DOUBLE": -1.0, "BOOL": False}.get(typ, "")
        out[attr] = value
    return out


def ensure_graph(settings: TigerGraphSettings, recreate: bool) -> None:
    admin = TG(dataclasses.replace(settings, graph=""))
    listing = admin.gsql("LS")
    exists = f"Graph {settings.graph}(" in listing
    if exists and recreate:
        print(f"dropping graph {settings.graph}")
        print(admin.gsql(f"DROP GRAPH {settings.graph} CASCADE").strip()[-200:])
        exists = False
    if not exists:
        print(f"creating graph {settings.graph}")
        print(admin.gsql(f"CREATE GRAPH {settings.graph}()").strip()[-200:])


def apply_schema(tg: TG, graph: str) -> None:
    try:
        present = {v["Name"] for v in tg.conn.getSchema(force=True).get("VertexTypes", [])}
    except Exception:
        present = set()
    jobs = []
    if not {"Event", "Chunk", "SourceRecord"} <= present:
        jobs.append(("base schema", SCHEMA_FILE))
    if "Claim" not in present:
        jobs.append(("claims schema", CLAIMS_SCHEMA_FILE))
    if not jobs:
        print("schema present")
        return
    for name, path in jobs:
        print(f"applying {name} (about a minute)")
        out = tg.gsql(path.read_text().replace("{graph}", graph).replace("{dim}", str(EMBEDDING_DIM)))
        if "succeeded" not in out:
            raise SystemExit(f"{name} change failed:\n{out[-2000:]}")


def installed_queries(tg: TG, graph: str) -> set[str]:
    listing = tg.gsql(f"USE GRAPH {graph}\nSHOW QUERY *")
    names = set(re.findall(r"CREATE (?:OR REPLACE )?(?:DISTRIBUTED )?QUERY (\w+)\(", listing))
    status = tg.gsql(f"USE GRAPH {graph}\nLS")
    return {n for n in names if re.search(rf"\b{n}\(.*\)\s*\(installed", status)}


def query_blocks() -> dict[str, str]:
    """queries.gsql split into one CREATE statement per query."""
    text = QUERY_FILE.read_text()
    parts = re.split(r"(?=^CREATE OR REPLACE QUERY )", text, flags=re.M)
    return {re.match(r"CREATE OR REPLACE QUERY (\w+)\(", p).group(1): p.replace("INSTALL QUERY ALL", "")
            for p in parts if p.startswith("CREATE OR REPLACE QUERY")}


def install_queries(tg: TG, graph: str, force: bool, only: list[str] | None = None) -> None:
    blocks = query_blocks()
    if only:
        print(f"reinstalling {only}")
        out = tg.gsql(f"USE GRAPH {graph}\n" + "\n".join(blocks[q] for q in only).replace("{graph}", graph)
                      + f"\nINSTALL QUERY {', '.join(only)}")
        if "failed: 0" not in out:
            raise SystemExit(out[-3000:])
        return
    wanted = set(blocks)
    if not force and wanted <= installed_queries(tg, graph):
        print(f"{len(wanted)} queries installed")
        return
    print(f"installing {len(wanted)} queries (several minutes)")
    out = tg.gsql(QUERY_FILE.read_text().replace("{graph}", graph))
    if "Query installation finished" not in out and "installed successfully" not in out.lower():
        missing = wanted - installed_queries(tg, graph)
        if missing:
            raise SystemExit(f"query installation failed for {sorted(missing)}:\n{out[-3000:]}")
    print("queries installed")


def clear_data(tg: TG) -> None:
    """Delete every vertex (and so every edge) so the load mirrors the files exactly."""
    vtypes, _ = schema_types()
    for vtype in vtypes:
        tg.conn.delVertices(vtype)
    print("cleared existing data")


def load_graph(tg: TG, send: bool = True) -> tuple[dict[str, int], dict[str, int]]:
    """Upserts the graph files; with send=False only counts what they hold."""
    vtypes, etypes = schema_types()
    vrows: dict[str, list] = defaultdict(list)
    with (GRAPH_DIR / "vertices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            v = json.loads(line)
            vrows[v["type"]].append((v["id"], defaults(vtypes[v["type"]], v)))
    erows: dict[tuple[str, str, str], list] = defaultdict(list)
    with (GRAPH_DIR / "edges.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            erows[(e["from_type"], e["type"], e["to_type"])].append(
                (e["from"], e["to"], defaults(etypes[e["type"]], e)))

    vcount: dict[str, int] = {}
    for vtype, rows in sorted(vrows.items()):
        if send:
            send_all(lambda part, vtype=vtype: tg.conn.upsertVertices(vtype, part),
                     [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)])
            print(f"  {vtype:<13} {len(rows):>6}")
        vcount[vtype] = len(rows)
    ecount: dict[str, int] = defaultdict(int)
    for (src, etype, dst), rows in sorted(erows.items()):
        if send:
            send_all(lambda part, k=(src, etype, dst): tg.conn.upsertEdges(*k, part),
                     [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)])
            print(f"  {etype:<16} {src}->{dst} {len(rows):>6}")
        ecount[etype] += len(rows)
    return vcount, dict(ecount)


def loaded_chunks(tg: TG) -> set[str]:
    """Chunks already in TigerGraph and linked from their document. A chunk's vertex and its
    vector are written by one request, so a chunk that is there has its vector."""
    present = {v["v_id"] for v in tg.conn.getVertices("Chunk", select="ordinal")}
    linked = {e["to_id"] for e in tg.conn.getEdgesByType("HAS_CHUNK")}
    return present & linked


def load_chunks(tg: TG, only_missing: bool = False) -> int:
    chunks = [json.loads(line) for line in (VECTOR_DIR / "chunks.jsonl").open(encoding="utf-8")]
    vectors = np.load(VECTOR_DIR / "embeddings.npy")
    if len(chunks) != len(vectors):
        raise SystemExit("chunks.jsonl and embeddings.npy disagree; rerun agentic.ingest.vectors")
    started = time.perf_counter()
    todo = list(range(len(chunks)))
    if only_missing:
        present = loaded_chunks(tg)
        todo = [i for i in todo if chunks[i]["id"] not in present]
        print(f"  {len(chunks) - len(todo)} already loaded; sending {len(todo)}")
    batches = [todo[k:k + VECTOR_BATCH] for k in range(0, len(todo), VECTOR_BATCH)]

    def send(batch: list[int]) -> None:
        part = [chunks[i] for i in batch]
        tg.conn.upsertVertices("Chunk", [
            (c["id"], {"doc_id": c["doc_id"], "ordinal": c["ordinal"], "title": c["title"],
                       "kind": c["kind"], "text": c["text"],
                       "text_fold": fold(c["title"] + "\n" + c["text"]),
                       "emb": vectors[i].tolist()})
            for i, c in zip(batch, part, strict=True)])
        tg.conn.upsertEdges("Doc", "HAS_CHUNK", "Chunk", [(c["doc_id"], c["id"], {}) for c in part])
        if batch[0] // VECTOR_BATCH % 100 == 0:
            print(f"  chunks from {batch[0]}/{len(chunks)} sent", flush=True)

    # Resuming means the link was too slow for many requests at once.
    send_all(send, batches, workers=2 if only_missing else WORKERS)
    print(f"  {len(todo)} chunks with vectors in {time.perf_counter() - started:.0f}s")
    return len(chunks)


def read_counts(tg: TG) -> tuple[dict[str, int], dict[str, int]]:
    _, etypes = schema_types()
    vertices = tg.conn.getVertexCount("*")
    edges = {e: tg.conn.getEdgeCount(e) for e in sorted(etypes)}
    return dict(sorted(vertices.items())), edges


def verify_and_write(tg: TG, expected_v: dict[str, int], expected_e: dict[str, int],
                     timeout_s: float = 300) -> None:
    deadline = time.time() + timeout_s
    while True:
        vertices, edges = read_counts(tg)
        bad = [(k, n, vertices.get(k)) for k, n in expected_v.items() if vertices.get(k) != n]
        bad += [(k, n, edges.get(k)) for k, n in expected_e.items() if edges.get(k) != n]
        if not bad or time.time() > deadline:
            break
        time.sleep(5)
    if bad:
        raise SystemExit(f"counts in TigerGraph differ from the files: {bad}")
    COUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    COUNTS_FILE.write_text(json.dumps({
        "graph": tg.settings.graph,
        "read_from": "TigerGraph (getVertexCount / getEdgeCount) after loading corpus.jsonl",
        "vertices": vertices, "vertices_total": sum(vertices.values()),
        "edges": edges, "edges_total": sum(edges.values()),
        "note": "edge counts are for the forward edge types; each also has a reverse edge rev_<NAME>",
    }, indent=2) + "\n")
    print(f"\ncounts verified; wrote {COUNTS_FILE.relative_to(ROOT)}")
    print(f"  vertices {sum(vertices.values())}  edges {sum(edges.values())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--reinstall", action="store_true")
    ap.add_argument("--skip-data", action="store_true", help="schema and queries only")
    ap.add_argument("--install", nargs="+", metavar="QUERY", help="reinstall just these queries")
    ap.add_argument("--resume", action="store_true",
                    help="after an interrupted load: keep what is loaded, send only the missing chunks")
    args = ap.parse_args()

    settings = TigerGraphSettings.from_env()
    ensure_graph(settings, args.recreate)
    tg = TG(settings)
    # A request that hangs on a slow link is given up after 90 s and sent again (send_all).
    tg.conn.customizeHeader(timeout=60_000)
    apply_schema(tg, settings.graph)
    install_queries(tg, settings.graph, args.reinstall or args.recreate, args.install)
    if args.skip_data or args.install:
        return
    if not args.resume:
        clear_data(tg)
        print("loading graph")
    expected_v, expected_e = load_graph(tg, send=not args.resume)
    print("loading chunks and vectors")
    expected_v["Chunk"] = load_chunks(tg, only_missing=args.resume)
    expected_e["HAS_CHUNK"] = expected_v["Chunk"]
    verify_and_write(tg, expected_v, expected_e)


if __name__ == "__main__":
    main()

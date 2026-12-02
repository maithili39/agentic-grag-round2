"""Chunk every document and embed the chunks for TigerGraph's vector index.

    python -m agentic.ingest.vectors path/to/corpus.jsonl

Embeddings come from a local ONNX model (no API key, no per-call cost, the same
numbers on every machine). They are cached on disk keyed by a hash of the exact
text embedded, so a rebuild embeds only text it has not seen. The vectors of the
Round 2 corpus ship with the code (agentic/ingest/embedding_cache.npz, written by
`--ship`), so a fresh clone embeds nothing and the build takes minutes; text
that differs from it is embedded as usual, and a stale entry is never used,
because its key is the hash of the text it was computed from.

Writes data/vectors/chunks.jsonl and data/vectors/embeddings.npy, which
agentic/tg/load.py loads as Chunk vertices with an `emb` vector attribute.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken

from agentic.config import CORPUS, VECTOR_DIR
from agentic.ingest.build_graph import doc_kind

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
# 400 tokens hold an event infobox plus its opening prose; the overlap keeps a
# sentence that straddles a boundary retrievable from either side. The model's
# window is 512 tokens, and the title is prepended to what is embedded.
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 60

ENCODING = tiktoken.get_encoding("cl100k_base")
CHUNKS_FILE = VECTOR_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = VECTOR_DIR / "embeddings.npy"
CACHE_FILE = VECTOR_DIR / "embedding_cache.npz"
SHIPPED_CACHE = Path(__file__).with_name("embedding_cache.npz")


_NOTICE = re.compile(r"\[Synthetic document:[^\]]*\]\s*")
_PUBLISHED = re.compile(r"^Published:\s*(\d{4})-(\d{2})-(\d{2})[^\n]*", re.M)
_MONTHS = ("January February March April May June July August September October November "
           "December").split()


def searchable_text(doc: dict) -> str:
    """The text that is chunked, embedded and searched.

    The notice that opens every synthetic document is dropped: it is about 200
    of the 330-400 characters of a source record, so left in, it dominates the
    embedding and every record looks alike to vector search. (The Doc vertex
    keeps the synthetic flag.) A source record's ISO publication date is also
    written out ("28 July 2028"), the way questions and other documents name it.
    """
    text = _NOTICE.sub("", doc["text"])
    return _PUBLISHED.sub(lambda m: f"{m.group(0)} ({int(m.group(3))} {_MONTHS[int(m.group(2)) - 1]} "
                                    f"{m.group(1)})", text)


def chunk_document(doc: dict) -> list[dict]:
    tokens = ENCODING.encode(searchable_text(doc), disallowed_special=())
    step = CHUNK_TOKENS - CHUNK_OVERLAP
    chunks = []
    for ordinal, start in enumerate(range(0, max(len(tokens), 1), step)):
        window = tokens[start:start + CHUNK_TOKENS]
        if not window:
            break
        text = ENCODING.decode(window)
        chunks.append({"id": f"{doc['doc_id']}:{ordinal}", "doc_id": doc["doc_id"],
                       "ordinal": ordinal, "title": doc["title"], "kind": doc_kind(doc),
                       "text": text})
        if start + CHUNK_TOKENS >= len(tokens):
            break
    return chunks


def embed_text(chunk: dict) -> str:
    return f"{chunk['title']}\n\n{chunk['text']}"


def text_hash(text: str) -> str:
    return hashlib.sha1(f"{EMBEDDING_MODEL}\n{text}".encode()).hexdigest()


def load_cache() -> dict[str, np.ndarray]:
    """The shipped vectors, then this machine's own (data/vectors) over them."""
    cache: dict[str, np.ndarray] = {}
    for path in (SHIPPED_CACHE, CACHE_FILE):
        if path.exists():
            data = np.load(path)
            cache.update(zip(data["keys"].tolist(), data["vectors"], strict=True))
    return cache


def ship_cache(corpus: Path) -> None:
    """Write the vectors this corpus needs, and only those, to SHIPPED_CACHE."""
    with corpus.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    keys = sorted({text_hash(embed_text(c)) for doc in docs for c in chunk_document(doc)})
    cache = load_cache()
    missing = [k for k in keys if k not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} chunk(s) are not embedded yet: run the build first")
    np.savez_compressed(SHIPPED_CACHE, keys=np.array(keys),
                        vectors=np.stack([cache[k] for k in keys]).astype(np.float32))
    print(f"wrote {len(keys)} vectors to {SHIPPED_CACHE} ({SHIPPED_CACHE.stat().st_size / 1e6:.1f} MB)")


def save_cache(cache: dict[str, np.ndarray]) -> None:
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    tmp = CACHE_FILE.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.array(keys), vectors=np.stack([cache[k] for k in keys]).astype(np.float32))
    tmp.replace(CACHE_FILE)


def build(corpus: Path) -> None:
    with corpus.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    chunks = [c for doc in docs for c in chunk_document(doc)]
    print(f"{len(chunks)} chunks from {len(docs)} documents")

    cache = load_cache()
    todo = [c for c in chunks if text_hash(embed_text(c)) not in cache]
    print(f"{len(chunks) - len(todo)} cached, {len(todo)} to embed with {EMBEDDING_MODEL}")
    if todo:
        from fastembed import TextEmbedding
        model = TextEmbedding(model_name=EMBEDDING_MODEL)
        started = time.perf_counter()
        batch = 256
        for i in range(0, len(todo), batch):
            window = todo[i:i + batch]
            vectors = list(model.embed([embed_text(c) for c in window], batch_size=32))
            for c, v in zip(window, vectors, strict=True):
                cache[text_hash(embed_text(c))] = np.asarray(v, dtype=np.float32)
            done = i + len(window)
            if done % (batch * 8) == 0 or done == len(todo):
                save_cache(cache)
                rate = done / max(time.perf_counter() - started, 1e-6)
                print(f"  {done}/{len(todo)}  {rate:.1f} chunks/s, "
                      f"~{(len(todo) - done) / max(rate, 1e-6) / 60:.1f} min left", flush=True)
        save_cache(cache)

    matrix = np.stack([cache[text_hash(embed_text(c))] for c in chunks]).astype(np.float32)
    if matrix.shape[1] != EMBEDDING_DIM:
        raise SystemExit(f"model gave {matrix.shape[1]} dimensions, schema declares {EMBEDDING_DIM}")
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(EMBEDDINGS_FILE, matrix)
    print(f"wrote {CHUNKS_FILE} and {EMBEDDINGS_FILE} {matrix.shape}")


def seed_cache(chunks_file: Path, embeddings_file: Path, corpus: Path) -> None:
    """Import vectors computed earlier for the same text (development convenience).

    Only rows whose text hashes identically are imported, so a seed from a
    differently chunked corpus adds nothing rather than adding wrong vectors.
    """
    titles = {}
    with corpus.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            titles[d["doc_id"]] = d["title"]
    rows = [json.loads(line) for line in chunks_file.open(encoding="utf-8")]
    vectors = np.load(embeddings_file)
    cache = load_cache()
    added = 0
    for row, vec in zip(rows, vectors, strict=True):
        if row["doc_id"] in titles:
            key = text_hash(f"{titles[row['doc_id']]}\n\n{row['text']}")
            if key not in cache:
                cache[key] = np.asarray(vec, dtype=np.float32)
                added += 1
    save_cache(cache)
    print(f"seeded {added} vectors into {CACHE_FILE}")


def embed_query(text: str) -> list[float]:
    global _MODEL
    if _MODEL is None:
        from fastembed import TextEmbedding
        _MODEL = TextEmbedding(model_name=EMBEDDING_MODEL)
    return next(iter(_MODEL.embed([text]))).tolist()


_MODEL = None


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ship":
        ship_cache(Path(sys.argv[2]) if len(sys.argv) > 2 else CORPUS)
    elif len(sys.argv) > 1 and sys.argv[1] == "--seed":
        seed_cache(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else CORPUS)
    else:
        build(Path(sys.argv[1]) if len(sys.argv) > 1 else CORPUS)

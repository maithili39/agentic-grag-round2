"""The local server behind the web page: the submitted results, and live questions.

    .venv/bin/python web/server.py            # then open http://localhost:8765

    GET  /api/results        both answer files with their questions, grades and traces
    GET  /api/doc?id=...     one corpus document, to read a citation
    GET  /api/status         the model, and whether TigerGraph answers
    POST /api/ask            {"question": "..."}: one JSON line per step, then the answer

It listens on this machine only and answers one question at a time; others wait their
turn. The API key stays in .env: the page never receives it, and errors are stripped of
anything like one. Hosted (Dockerfile), WEB_PUBLIC=1 opens it to everyone and
WEB_DAILY_QUESTIONS caps the day's cost.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import time
import traceback
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic.agent.agent import Agent, NoAnswer, with_sources  # noqa: E402
from agentic.agent.tools import Tools, _rows  # noqa: E402
from agentic.config import (  # noqa: E402
    CORPUS,
    LOG_DIR,
    ConfigError,
    LLMSettings,
    TigerGraphSettings,
)
from agentic.llm import LLM  # noqa: E402
from agentic.tg.client import TG, TigerGraphUnavailable  # noqa: E402

PORT = int(os.getenv("PORT", "8765"))
DIST = Path(__file__).with_name("dist")
SUBMISSION = ROOT / "submission"
MAX_QUESTION = 1000
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}", "localhost:5173", "127.0.0.1:5173"}  # 5173: npm run dev
_KEY = re.compile(r"(AQ\.|AIza|gsk_)[A-Za-z0-9_.-]+")
PUBLIC = os.getenv("WEB_PUBLIC") == "1"
# Original question files are available locally. The image carries a question-only
# map so the Results page can display them without shipping the organizer dataset.
QUESTIONS = Path(os.getenv("QUESTIONS_DIR") or CORPUS.parent)
QUESTION_MAP = Path(__file__).with_name("questions.json")
WAKE_S = 240
DAILY = int(os.getenv("WEB_DAILY_QUESTIONS", "60"))
MAX_WAITING = 5
_busy = threading.Lock()
_warm = threading.Event()
_waiting = threading.Semaphore(MAX_WAITING)
_count_lock = threading.Lock()
_asked = {"day": "", "n": 0}


def within_daily_limit() -> bool:
    """Counts a question against the day's limit; a page on this machine only has none."""
    if not PUBLIC:
        return True
    today = datetime.now(UTC).date().isoformat()
    with _count_lock:
        if _asked["day"] != today:
            _asked.update(day=today, n=0)
        _asked["n"] += 1
        return _asked["n"] <= DAILY


class WebAgent(Agent):
    """The same agent, which also shows its answer before the last check of its status."""
    draft = staticmethod(lambda text: None)

    def _status_check(self, question, final, rounds, trace):
        self.draft(with_sources(final.get("answer"), final.get("sources", "")))
        return super()._status_check(question, final, rounds, trace)


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()] if path.exists() else []


def slim(step: dict) -> dict:
    """A trace step without its 384-number search vector."""
    if "params" in step:
        step = {**step, "params": {k: v for k, v in step["params"].items() if k != "qv"}}
    return step


def results() -> dict:
    metrics_path = SUBMISSION / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    grades = {g["qid"]: g for g in rows(SUBMISSION / "judge_public.jsonl")}
    packaged_questions = json.loads(QUESTION_MAP.read_text(encoding="utf-8")) if QUESTION_MAP.exists() else {}
    out = {}
    for name in ("public", "hidden"):
        questions = {**packaged_questions,
                     **{q["qid"]: q["question"] for q in rows(QUESTIONS / f"questions_{name}.jsonl")}}
        answers = []
        for a in rows(SUBMISSION / f"answers_{name}.jsonl"):
            g = grades.get(a["qid"], {})
            answers.append({**{k: v for k, v in a.items() if k != "evidence_doc_ids"},
                            "question": questions.get(a["qid"], a["qid"]), "trace": [slim(s) for s in a["trace"]],
                            "style": g.get("style"), "score": g.get("score"), "reason": g.get("reason"),
                            "expected_status": g.get("expected_status")})
        out[name] = {"metrics": metrics.get(name), "answers": answers}
    return {"sets": out, "model": metrics.get("pricing", {}).get("model")}


@lru_cache(maxsize=1)
def agent_parts() -> tuple[TG, LLM]:
    tg = TG()
    LOG_DIR.mkdir(exist_ok=True)
    tg.set_log(LOG_DIR / "tigergraph_query_log_web.jsonl")
    return tg, LLM()


def connect(waiting=lambda text: None) -> tuple[TG, LLM]:
    """The agent's connections. An idle TigerGraph Cloud workspace starts on the first
    request but refuses requests until it is up, so it is asked again until it answers."""
    if not TigerGraphSettings.from_env().secret:
        return agent_parts()
    deadline = time.monotonic() + WAKE_S
    while True:
        try:
            tg, llm = agent_parts()
            tg.conn.runInstalledQuery("vocabulary", {})
            return tg, llm
        except ConfigError:
            raise
        except Exception as exc:
            agent_parts.cache_clear()  # also renews an expired token
            if time.monotonic() > deadline:
                raise TigerGraphUnavailable(type(exc).__name__) from exc
            waiting("Waking up TigerGraph Cloud")
            time.sleep(5)


def document(doc_id: str) -> dict | None:
    """A document as TigerGraph holds it: its chunks, joined where they overlap."""
    tg, _ = connect()
    result = tg.query("doc_chunks", {"doc_id": doc_id}).result
    docs = _rows(result, "doc")
    if not docs:
        return None
    text = ""
    for row in sorted(_rows(result, "chunks"), key=lambda c: c["ordinal"]):
        chunk = row["text"].strip("�")
        shared = next((n for n in range(min(len(text), len(chunk)), 0, -1) if text.endswith(chunk[:n])), 0)
        text += chunk[shared:]
    return {"doc_id": doc_id, "title": docs[0]["title"], "text": text}


class Handler(BaseHTTPRequestHandler):
    # Each response states its length, or streams in chunks: both pass through a host's proxy as sent.
    protocol_version = "HTTP/1.1"
    timeout = 60  # a stalled or idle connection is dropped

    def log_message(self, fmt, *args):
        pass

    def allowed(self) -> bool:
        """Only this site's own pages: another website open in the browser must not be able
        to ask questions here."""
        origin = self.headers.get("Origin")
        if PUBLIC:
            return not origin or urlparse(origin).netloc == self.headers.get("Host")
        return self.headers.get("Host") in HOSTS and (not origin or urlparse(origin).netloc in HOSTS)

    def send(self, code: int, body: bytes, kind: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code: int = 200) -> None:
        self.send(code, json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):  # noqa: N802 (the base class's name)
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return self.static(url.path)
        if not self.allowed():
            return self.json({"error": "Open this page at its own address."}, 403)
        if url.path == "/api/results":
            return self.json(results())
        if url.path == "/api/doc":
            try:
                doc = document((parse_qs(url.query).get("id") or [""])[0])
            except Exception as exc:
                print(f"document: {type(exc).__name__}", file=sys.stderr, flush=True)
                return self.json({"error": "The database isn't available right now. Try again in a minute."}, 503)
            return self.json(doc) if doc else self.json({"error": "That document is not in the corpus."}, 404)
        if url.path == "/api/status":
            s = LLMSettings.from_env()
            tg = TigerGraphSettings.from_env()  # a connection, not a query: queries are logged as evidence
            try:
                if not tg.secret:  # the cloud wakes when asked, so it is not checked
                    socket.create_connection((urlparse(tg.host).hostname or tg.host, int(tg.port)), timeout=2).close()
                up = True
            except (OSError, ValueError):
                up = False
            return self.json({"model": s.model, "provider": s.provider, "tigergraph": up, "cloud": bool(tg.secret),
                              "price_in": s.price_input_per_m, "price_out": s.price_output_per_m})
        return self.json({"error": "Not found."}, 404)

    def static(self, path: str) -> None:
        file = (DIST / path.lstrip("/")).resolve()
        if not file.is_relative_to(DIST.resolve()) or not file.is_file():
            file = DIST / "index.html"
        if not file.exists():
            return self.send(503, b"The page is not built yet. In web/: npm install, then npm run build.",
                             "text/plain; charset=utf-8")
        kind = guess_type(file.name)[0] or "application/octet-stream"
        if file.suffix == ".js":
            kind = "text/javascript"
        self.send(200, file.read_bytes(), kind)

    def do_POST(self):  # noqa: N802
        if not self.allowed():
            return self.json({"error": "Open this page at its own address."}, 403)
        if urlparse(self.path).path != "/api/ask" or "application/json" not in self.headers.get("Content-Type", ""):
            return self.json({"error": "Not found."}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            question = str(json.loads(self.rfile.read(min(length, 20_000))).get("question", "")).strip()
        except (ValueError, AttributeError):
            return self.json({"error": "The question could not be read."}, 400)
        if not question or len(question) > MAX_QUESTION:
            return self.json({"error": f"Write a question of up to {MAX_QUESTION} characters."}, 400)
        if not _waiting.acquire(blocking=False):
            return self.json({"error": "Several people are asking right now. Try again in a minute."}, 429)
        try:
            if not within_daily_limit():
                return self.json({"error": "Today's limit on questions has been reached. Try again tomorrow."}, 429)
            self.stream(question)
        finally:
            _waiting.release()

    def stream(self, question: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.close_connection = True

        def line(kind: str, data) -> None:
            body = (json.dumps({"type": kind, "data": data}, ensure_ascii=False, default=str) + "\n").encode()
            self.wfile.write(b"%X\r\n%s\r\n" % (len(body), body))
            self.wfile.flush()

        try:
            self.answer(question, line)
            self.wfile.write(b"0\r\n\r\n")  # the end of the stream
        except OSError:
            pass

    def answer(self, question: str, line) -> None:
        while not _warm.wait(2):
            line("waiting", "Starting up")
        while not _busy.acquire(timeout=2):
            line("waiting", "Waiting for another question to finish")  # or notices a closed page
        try:
            tg, llm = connect(lambda text: line("waiting", text))
            run_id = "web-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            # A closed page makes line() fail, which stops the question and its cost.
            agent = WebAgent(tg, llm, Tools(tg), run_id)
            agent.draft = lambda text: line("draft", text)
            record = agent.answer("web", question, observer=lambda s: line("step", slim(s)))
            line("answer", {k: v for k, v in record.items() if k not in ("trace", "evidence_doc_ids")})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print("the page was closed; question stopped", flush=True)
        except Exception as exc:
            print(_KEY.sub("<key>", traceback.format_exc()), file=sys.stderr, flush=True)
            agent_parts.cache_clear()
            message = {
                TigerGraphUnavailable: "The database isn't available right now. Try again in a minute.",
                NoAnswer: "No usable answer came back. Ask again.",
            }.get(type(exc), "The model isn't available right now. Try again in a minute.")
            try:
                line("error", message)
            except OSError:
                pass
        finally:
            _busy.release()


def warm_up() -> None:
    """Load the clients and the search model now, not during the first question."""
    try:
        from agentic.ingest.vectors import embed_query
        LLM()
        embed_query("ready")
    except Exception as exc:  # the results can still be read; a question will report it
        print(f"not ready for questions: {type(exc).__name__}", file=sys.stderr, flush=True)
    finally:
        _warm.set()


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0" if PUBLIC else "127.0.0.1", PORT), Handler)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

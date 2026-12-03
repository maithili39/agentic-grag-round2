"""The local server behind the web page: the submitted results, and live questions.

    .venv/bin/python web/server.py            # then open http://localhost:8765

    GET  /api/results        both answer files with their questions, grades and traces
    GET  /api/doc?id=...     one corpus document, to read a citation
    GET  /api/status         the model, and whether TigerGraph answers
    POST /api/ask            {"question": "..."}: one JSON line per step, then the answer

It listens on this machine only and answers one question at a time. The API key stays
in .env: the page never receives it, and errors are stripped of anything like one.
"""
from __future__ import annotations

import json
import re
import socket
import sys
import threading
import traceback
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic.agent.agent import Agent, NoAnswer  # noqa: E402
from agentic.agent.tools import Tools  # noqa: E402
from agentic.config import CORPUS, LOG_DIR, LLMSettings, TigerGraphSettings  # noqa: E402
from agentic.llm import LLM  # noqa: E402
from agentic.tg.client import TG, TigerGraphUnavailable  # noqa: E402

PORT = 8765
DIST = Path(__file__).with_name("dist")
SUBMISSION = ROOT / "submission"
MAX_QUESTION = 1000
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}", "localhost:5173", "127.0.0.1:5173"}  # 5173: npm run dev
_KEY = re.compile(r"(AQ\.|AIza|gsk_)[A-Za-z0-9_.-]+")
_busy = threading.Lock()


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
    out = {}
    for name in ("public", "hidden"):
        questions = {q["qid"]: q["question"] for q in rows(CORPUS.parent / f"questions_{name}.jsonl")}
        answers = []
        for a in rows(SUBMISSION / f"answers_{name}.jsonl"):
            g = grades.get(a["qid"], {})
            answers.append({**{k: v for k, v in a.items() if k != "evidence_doc_ids"},
                            "question": questions.get(a["qid"], ""), "trace": [slim(s) for s in a["trace"]],
                            "style": g.get("style"), "score": g.get("score"), "reason": g.get("reason"),
                            "expected_status": g.get("expected_status")})
        out[name] = {"metrics": metrics.get(name), "answers": answers}
    return {"sets": out, "model": metrics.get("pricing", {}).get("model")}


@lru_cache(maxsize=1)
def corpus() -> dict[str, dict]:
    return {d["doc_id"]: d for d in rows(CORPUS)}


@lru_cache(maxsize=1)
def agent_parts() -> tuple[TG, LLM]:
    tg = TG()
    LOG_DIR.mkdir(exist_ok=True)
    tg.set_log(LOG_DIR / "tigergraph_query_log_web.jsonl")
    return tg, LLM()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # the answer stream ends when the connection closes

    def log_message(self, fmt, *args):
        pass

    def allowed(self) -> bool:
        """Only this machine's own pages: another website open in the browser must not be
        able to ask questions here."""
        origin = self.headers.get("Origin")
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
        if not self.allowed():
            return self.json({"error": "Open this page from this computer."}, 403)
        url = urlparse(self.path)
        if url.path == "/api/results":
            return self.json(results())
        if url.path == "/api/doc":
            doc = corpus().get((parse_qs(url.query).get("id") or [""])[0])
            return self.json({k: doc.get(k) for k in ("doc_id", "title", "text", "url")}) if doc else \
                self.json({"error": "That document is not in the corpus."}, 404)
        if url.path == "/api/status":
            s = LLMSettings.from_env()
            tg = TigerGraphSettings.from_env()  # a connection, not a query: queries are logged as evidence
            try:
                socket.create_connection((urlparse(tg.host).hostname or tg.host, int(tg.port)), timeout=2).close()
                up = True
            except (OSError, ValueError):
                up = False
            return self.json({"model": s.model, "provider": s.provider, "tigergraph": up, "busy": _busy.locked(),
                              "price_in": s.price_input_per_m, "price_out": s.price_output_per_m})
        return self.static(url.path)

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
            return self.json({"error": "Open this page from this computer."}, 403)
        if urlparse(self.path).path != "/api/ask" or "application/json" not in self.headers.get("Content-Type", ""):
            return self.json({"error": "Not found."}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            question = str(json.loads(self.rfile.read(min(length, 20_000))).get("question", "")).strip()
        except (ValueError, AttributeError):
            return self.json({"error": "The question could not be read."}, 400)
        if not question or len(question) > MAX_QUESTION:
            return self.json({"error": f"Write a question of up to {MAX_QUESTION} characters."}, 400)
        if not _busy.acquire(blocking=False):
            return self.json({"error": "Another question is being answered. Try again when it finishes."}, 409)
        try:
            self.stream(question)
        finally:
            _busy.release()

    def stream(self, question: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def line(kind: str, data) -> None:
            self.wfile.write((json.dumps({"type": kind, "data": data}, ensure_ascii=False, default=str) + "\n").encode())
            self.wfile.flush()

        try:
            tg, llm = agent_parts()
            run_id = "web-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            # A closed page makes line() fail, which stops the question and its cost.
            record = Agent(tg, llm, Tools(tg), run_id).answer("web", question, observer=lambda s: line("step", slim(s)))
            line("answer", {k: v for k, v in record.items() if k not in ("trace", "evidence_doc_ids")})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print("the page was closed; question stopped", flush=True)
        except Exception as exc:
            print(_KEY.sub("<key>", traceback.format_exc()), file=sys.stderr, flush=True)
            agent_parts.cache_clear()
            message = {
                TigerGraphUnavailable: "TigerGraph isn't running. Start it with: docker start tg-round2",
                NoAnswer: "The model didn't give a usable answer. Ask again.",
            }.get(type(exc), f"The model service returned an error ({type(exc).__name__}). Wait a moment and ask again.")
            try:
                line("error", message)
            except OSError:
                pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

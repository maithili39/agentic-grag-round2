"""Runtime configuration: the one place settings are read from the environment.

Both question sets must run with the same code and the same settings (brief,
"metrics.json"), so nothing below may be overridden per run or per question.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
GRAPH_DIR = DATA_DIR / "graph"
VECTOR_DIR = DATA_DIR / "vectors"
CORPUS = Path(os.getenv("CORPUS_PATH") or
              ROOT / "hackathon_dataset_round2/hackathon-resources-round2/corpus.jsonl")
LOG_DIR = ROOT / "logs"


class ConfigError(RuntimeError):
    pass


def _get(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _require(name: str) -> str:
    value = _get(name)
    if not value:
        raise ConfigError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


@dataclass(frozen=True)
class LLMSettings:
    model: str
    temperature: float
    seed: int
    max_output_tokens: int
    reasoning_effort: str
    keys: tuple[str, ...]
    price_input_per_m: float
    price_output_per_m: float

    @classmethod
    def from_env(cls) -> LLMSettings:
        primary = _require("GROQ_API_KEY")
        extra = [k.strip() for k in _get("GROQ_API_KEYS").split(",") if k.strip()]
        keys = tuple(dict.fromkeys([primary, *extra]))
        return cls(
            model=_get("LLM_MODEL", "openai/gpt-oss-120b"),
            temperature=float(_get("LLM_TEMPERATURE", "0")),
            seed=int(_get("LLM_SEED", "2028")),
            max_output_tokens=int(_get("LLM_MAX_OUTPUT_TOKENS", "2000")),
            reasoning_effort=_get("LLM_REASONING_EFFORT", "medium"),
            keys=keys,
            price_input_per_m=float(_get("LLM_PRICE_INPUT_PER_M", "0.15")),
            price_output_per_m=float(_get("LLM_PRICE_OUTPUT_PER_M", "0.60")),
        )


@dataclass(frozen=True)
class TigerGraphSettings:
    """Local Community Edition (docker-compose.yml) or TigerGraph Cloud.

    With TG_SECRET set, the client authenticates with a token minted from that
    secret, which is what TigerGraph Cloud requires. Without it, username and
    password are used, which is the Community Edition default.
    """

    host: str
    port: str
    graph: str
    username: str
    password: str
    secret: str

    @classmethod
    def from_env(cls) -> TigerGraphSettings:
        return cls(
            host=_get("TG_HOST", "http://localhost").rstrip("/"),
            port=_get("TG_PORT", "14240"),
            graph=_get("TG_GRAPH", "OlympicsR2"),
            username=_get("TG_USERNAME", "tigergraph"),
            password=_get("TG_PASSWORD", "tigergraph"),
            secret=_get("TG_SECRET"),
        )


def llm_prices() -> tuple[str, float, float]:
    """(model, USD per million input tokens, per million output tokens), readable without a key."""
    return (_get("LLM_MODEL", "openai/gpt-oss-120b"),
            float(_get("LLM_PRICE_INPUT_PER_M", "0.15")),
            float(_get("LLM_PRICE_OUTPUT_PER_M", "0.60")))

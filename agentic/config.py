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


# Each provider: the environment variables holding its keys, its OpenAI-style
# endpoint (None: the provider's own client), and the default model.
PROVIDERS = {
    "groq": {"key": "GROQ_API_KEY", "keys": "GROQ_API_KEYS", "base_url": None,
             "model": "openai/gpt-oss-120b"},
    "gemini": {"key": "GEMINI_API_KEY", "keys": "GEMINI_API_KEYS",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": ""},
}


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    temperature: float
    seed: int
    max_output_tokens: int
    reasoning_effort: str
    keys: tuple[str, ...]
    price_input_per_m: float
    price_output_per_m: float
    base_url: str | None = None

    @classmethod
    def from_env(cls, prefix: str = "LLM_") -> LLMSettings:
        """The agent's settings (LLM_*), or with prefix="GRADER_" the grader's: each
        GRADER_ value falls back to the LLM_ one, so the grader stays on the model
        it was calibrated with unless it is set apart on purpose."""
        def get(name: str, default: str = "") -> str:
            return _get(f"{prefix}{name}") or _get(f"LLM_{name}", default)

        provider = get("PROVIDER", "groq").lower()
        if provider not in PROVIDERS:
            raise ConfigError(f"{prefix}PROVIDER={provider!r}; providers are {', '.join(PROVIDERS)}")
        p = PROVIDERS[provider]
        primary = _require(p["key"])
        extra = [k.strip() for k in _get(p["keys"]).split(",") if k.strip()]
        model = get("MODEL", p["model"])
        if not model:
            raise ConfigError(f"{prefix}MODEL is not set (no default model for {provider})")
        return cls(
            provider=provider,
            model=model,
            temperature=float(get("TEMPERATURE", "0")),
            seed=int(get("SEED", "2028")),
            max_output_tokens=int(get("MAX_OUTPUT_TOKENS", "2000")),
            reasoning_effort=get("REASONING_EFFORT", "medium"),
            keys=tuple(dict.fromkeys([primary, *extra])),
            price_input_per_m=float(get("PRICE_INPUT_PER_M", "0.15")),
            price_output_per_m=float(get("PRICE_OUTPUT_PER_M", "0.60")),
            base_url=get("BASE_URL") or p["base_url"],
        )

    @classmethod
    def for_grader(cls) -> LLMSettings:
        return cls.from_env("GRADER_")


@dataclass(frozen=True)
class AgentBudget:
    """How much tool output one model call carries. Groq's free tier refuses a request
    whose input plus output cap exceeds 8,000 tokens, which is where 12,000
    characters of evidence comes from; a provider without that cap can take more."""
    evidence_chars: int
    result_chars: int

    @classmethod
    def from_env(cls) -> AgentBudget:
        return cls(evidence_chars=int(_get("AGENT_EVIDENCE_CHARS", "12000")),
                   result_chars=int(_get("AGENT_RESULT_CHARS", "7000")))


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
    provider = _get("LLM_PROVIDER", "groq").lower()
    return (_get("LLM_MODEL", PROVIDERS.get(provider, PROVIDERS["groq"])["model"]),
            float(_get("LLM_PRICE_INPUT_PER_M", "0.15")),
            float(_get("LLM_PRICE_OUTPUT_PER_M", "0.60")))

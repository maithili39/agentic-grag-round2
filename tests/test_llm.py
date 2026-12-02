"""The LLM layer across providers: settings, a parameter a provider refuses, billed tokens.

A fake client stands in for the provider; no network.
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest

from agentic.config import ConfigError, LLMSettings
from agentic.llm import LLM, unsupported_param


@pytest.fixture
def env(monkeypatch):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "GRADER_PROVIDER", "GRADER_MODEL",
              "GEMINI_API_KEY", "GEMINI_API_KEYS", "GROQ_API_KEYS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    return monkeypatch


def test_each_provider_reads_its_own_keys_and_endpoint(env):
    groq = LLMSettings.from_env()
    assert (groq.provider, groq.model, groq.base_url, groq.keys) == ("groq", "openai/gpt-oss-120b", None, ("gsk_test",))
    env.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        LLMSettings.from_env()
    env.setenv("GEMINI_API_KEY", "g1")
    env.setenv("GEMINI_API_KEYS", "g2, g1")
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        LLMSettings.from_env()  # no default Gemini model: it is chosen by measurement
    env.setenv("LLM_MODEL", "gemini-test")
    gem = LLMSettings.from_env()
    assert gem.provider == "gemini" and gem.keys == ("g1", "g2") and "googleapis.com" in gem.base_url


def test_the_grader_keeps_its_own_model_when_the_agent_moves(env):
    env.setenv("LLM_PROVIDER", "gemini")
    env.setenv("GEMINI_API_KEY", "g1")
    env.setenv("LLM_MODEL", "gemini-test")
    env.setenv("GRADER_PROVIDER", "groq")
    env.setenv("GRADER_MODEL", "openai/gpt-oss-120b")
    grader, agent = LLMSettings.for_grader(), LLMSettings.from_env()
    assert (grader.provider, grader.model, agent.provider) == ("groq", "openai/gpt-oss-120b", "gemini")
    assert grader.temperature == agent.temperature  # unset GRADER_ values fall back to LLM_


def test_an_unsupported_parameter_is_named_only_when_the_provider_says_so():
    sent = {"seed": 1, "parallel_tool_calls": False, "model": "m"}
    assert unsupported_param("Invalid JSON payload received. Unknown name \"seed\"", sent) == "seed"
    assert unsupported_param("parallel_tool_calls is not supported", sent) == "parallel_tool_calls"
    assert unsupported_param("tool_use_failed: the model wrote a bad call", sent) == ""
    assert unsupported_param("Unknown name \"reasoning_effort\"", sent) == ""  # not sent: nothing to drop


def _response(text="ok", prompt=100, completion=10, total=None):
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                            total_tokens=total if total is not None else prompt + completion)
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


class _FakeClient:
    """Refuses `seed` like a provider that does not take it, then answers."""

    def __init__(self, total=None):
        self.sent: list[dict] = []
        self.total = total
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create)))

    def create(self, **kwargs):
        self.sent.append(dict(kwargs))
        if "seed" in kwargs:
            request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            raise openai.BadRequestError('Invalid JSON payload received. Unknown name "seed"',
                                         response=httpx.Response(400, request=request), body=None)
        return SimpleNamespace(headers={}, parse=lambda: _response(total=self.total))


def _llm(env, client):
    env.setenv("LLM_PROVIDER", "gemini")
    env.setenv("GEMINI_API_KEY", "g1")
    env.setenv("LLM_MODEL", "gemini-test")
    env.setattr(LLM, "_make", lambda self: client)
    return LLM()


def test_a_refused_parameter_is_dropped_recorded_and_not_sent_again(env):
    client = _FakeClient()
    llm = _llm(env, client)
    # rejections_ok is how the agent calls: a refused parameter must not pass for a bad tool call
    c = llm.complete([{"role": "user", "content": "hi"}], rejections_ok=True)
    assert c.text == "ok" and llm.dropped == {"seed"}
    assert "seed" in client.sent[0] and "seed" not in client.sent[1]
    llm.complete([{"role": "user", "content": "again"}])
    assert "seed" not in client.sent[-1] and len(client.sent) == 3


def test_billed_reasoning_tokens_left_out_of_completion_tokens_are_counted(env):
    llm = _llm(env, _FakeClient(total=400))
    c = llm.complete([{"role": "user", "content": "hi"}])
    assert (c.input_tokens, c.output_tokens) == (100, 300)


class _SilentClient(_FakeClient):
    """Refuses `refuse` with a 400 that names nothing, as Gemini does for `seed`; or,
    with refuse=None, refuses every request; or answers with a generation failure."""

    def __init__(self, refuse="seed", message="Error code: 400"):
        super().__init__()
        self.refuse, self.message = refuse, message

    def create(self, **kwargs):
        self.sent.append(dict(kwargs))
        if self.refuse is None or self.refuse in kwargs:
            request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            raise openai.BadRequestError(self.message, response=httpx.Response(400, request=request), body=None)
        return SimpleNamespace(headers={}, parse=lambda: _response())


def test_a_parameter_refused_without_a_name_is_found_by_leaving_each_out(env):
    client = _SilentClient(refuse="seed")
    llm = _llm(env, client)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    c = llm.complete([{"role": "user", "content": "hi"}], tools=tools, rejections_ok=True)
    assert c.text == "ok" and llm.dropped == {"seed"}  # only the culprit, not the others tried
    assert "seed" not in client.sent[-1] and "parallel_tool_calls" in client.sent[-1]


def test_a_request_the_provider_never_accepts_stops_instead_of_reading_as_no_answer(env):
    llm = _llm(env, _SilentClient(refuse=None))
    with pytest.raises(openai.BadRequestError):
        llm.complete([{"role": "user", "content": "hi"}], rejections_ok=True)
    assert llm.dropped == set()


def test_a_malformed_generated_tool_call_is_still_returned_for_another_try(env):
    llm = _llm(env, _SilentClient(refuse=None, message="Error code: 400 - {'code': 'tool_use_failed'}"))
    c = llm.complete([{"role": "user", "content": "hi"}], rejections_ok=True)
    assert c.text.startswith("rejected by provider") and c.output_tokens == 0

"""The LLM client. Every model call in the system goes through `LLM.complete`.

Token counts are the provider's billed `usage` (reasoning tokens included in the
output count), never a local estimate: the brief scores tokens and cost, and the
honest number is the one that was billed.

Temperature 0 and a fixed seed are sent on every call so that a judge re-running
a question gets the same plan and answer as far as the provider allows.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from groq import APIConnectionError, APIStatusError, BadRequestError, Groq, RateLimitError

from agentic.config import LLMSettings

_MAX_ATTEMPTS = 8
_MAX_SLEEP_S = 60.0
_HEADROOM_TOKENS = 3000


class QuotaExhausted(RuntimeError):
    """Every configured key is out of quota for longer than a call should wait."""


TOOL_CALL_FAILED = "tool_use_failed"
TOO_LARGE = "request_too_large"


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    ms: float
    throttled_ms: float
    finish_reason: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments"}]

    @property
    def assistant_message(self) -> dict:
        """The reply as a chat message, to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.text or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in self.tool_calls]
        return msg

    def json(self) -> dict:
        """The reply as a JSON object; tolerant of a fenced or prefixed block."""
        text = self.text.strip()
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else {"_value": value}
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        return {}


class LLM:
    def __init__(self, settings: LLMSettings | None = None):
        self.settings = settings or LLMSettings.from_env()
        self._keys = list(self.settings.keys)
        self._i = 0
        self._client = self._make()
        self._remaining: int | None = None
        self._reset_s = 0.0

    def _make(self) -> Groq:
        return Groq(api_key=self._keys[self._i], timeout=120.0, max_retries=0)

    def _rotate(self) -> bool:
        if len(self._keys) < 2:
            return False
        self._i = (self._i + 1) % len(self._keys)
        self._client = self._make()
        self._remaining = None
        return True

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        s = self.settings
        return input_tokens / 1e6 * s.price_input_per_m + output_tokens / 1e6 * s.price_output_per_m

    def complete(self, messages: list[dict[str, Any]], *, json_mode: bool = False,
                 tools: list[dict] | None = None, tool_choice: str = "required",
                 max_tokens: int | None = None, reasoning_effort: str | None = None,
                 seed_offset: int = 0, rejections_ok: bool = False) -> Completion:
        s = self.settings
        kwargs: dict[str, Any] = {
            "model": s.model, "messages": messages, "temperature": s.temperature,
            "seed": s.seed + seed_offset, "max_tokens": max_tokens or s.max_output_tokens,
        }
        effort = reasoning_effort or s.reasoning_effort
        if effort:
            kwargs["reasoning_effort"] = effort
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
            kwargs["parallel_tool_calls"] = False

        started = time.perf_counter()
        throttled = 0.0
        # Round-robin over the keys, one call each: a single call can use most of
        # one key's per-minute token allowance, so spreading calls avoids 429s.
        if not self._rotate() and self._remaining is not None and self._remaining < _HEADROOM_TOKENS:
            wait = min(self._reset_s, _MAX_SLEEP_S)
            if wait > 0:
                time.sleep(wait)
                throttled += wait
        last: Exception | None = None
        tried_without_json = False
        limited = 0
        for attempt in range(_MAX_ATTEMPTS + len(self._keys)):
            try:
                raw = self._client.chat.completions.with_raw_response.create(**kwargs)
                self._note(raw.headers)
                resp = raw.parse()
                choice = resp.choices[0]
                usage = resp.usage
                return Completion(
                    text=(choice.message.content or "").strip(),
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    ms=round((time.perf_counter() - started) * 1000, 1),
                    throttled_ms=round(throttled * 1000, 1),
                    finish_reason=choice.finish_reason or "",
                    tool_calls=[{"id": tc.id, "name": tc.function.name,
                                 "arguments": tc.function.arguments or "{}"}
                                for tc in (choice.message.tool_calls or [])],
                )
            except RateLimitError as exc:
                last = exc
                limited += 1
                wait = _retry_after(exc, attempt)
                if limited % max(len(self._keys), 1) and self._rotate():
                    continue  # another key may have room right now
                if wait > _MAX_SLEEP_S * 5:
                    raise QuotaExhausted(f"rate limited for {wait:.0f}s on every key") from exc
                wait = min(wait, _MAX_SLEEP_S)
                time.sleep(wait)
                throttled += wait
                self._rotate()
            except BadRequestError as exc:
                # The provider validates a generated tool call and rejects a
                # malformed one with a 400. That is the model's mistake, not a
                # broken request: it is returned so the caller can ask again.
                if rejections_ok or (tools and TOOL_CALL_FAILED in str(exc)):
                    return Completion(text=f"rejected by provider: {str(exc)[:600]}",
                                      input_tokens=0, output_tokens=0,
                                      ms=round((time.perf_counter() - started) * 1000, 1),
                                      throttled_ms=round(throttled * 1000, 1),
                                      finish_reason=TOOL_CALL_FAILED)
                # A JSON-mode generation the provider could not validate. Retry
                # once without the constraint; the parser above still extracts
                # the object from plain text.
                if json_mode and not tried_without_json and "json" in str(exc).lower():
                    kwargs.pop("response_format", None)
                    tried_without_json = True
                    last = exc
                    continue
                raise
            except (APIStatusError, APIConnectionError) as exc:
                status = getattr(exc, "status_code", 500) or 500
                if status == 413 and rejections_ok:
                    # One request above the per-minute token allowance. Not
                    # retryable as is: the caller must send less.
                    return Completion(text=f"rejected by provider: request too large: {str(exc)[:300]}",
                                      input_tokens=0, output_tokens=0,
                                      ms=round((time.perf_counter() - started) * 1000, 1),
                                      throttled_ms=round(throttled * 1000, 1), finish_reason=TOO_LARGE)
                if status < 500 and not isinstance(exc, APIConnectionError):
                    raise
                last = exc
                wait = min(2.0 * 2 ** attempt, _MAX_SLEEP_S)
                time.sleep(wait)
                throttled += wait
        raise RuntimeError(f"LLM call failed after {_MAX_ATTEMPTS} attempts: {last}") from last

    def _note(self, headers) -> None:
        try:
            self._remaining = int(headers.get("x-ratelimit-remaining-tokens"))
            self._reset_s = _duration(headers.get("x-ratelimit-reset-tokens") or "0s")
        except (TypeError, ValueError):
            self._remaining = None


def _duration(text: str) -> float:
    text = (text or "").strip()
    if text.endswith("ms"):
        return float(text[:-2]) / 1000
    total, num = 0.0, ""
    for ch in text:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch == "h":
            total, num = total + float(num or 0) * 3600, ""
        elif ch == "m":
            total, num = total + float(num or 0) * 60, ""
        elif ch == "s":
            total, num = total + float(num or 0), ""
    return total + (float(num) if num else 0.0)


def _retry_after(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            return float(header) + 0.5
        except ValueError:
            pass
    return min(2.0 * 2 ** attempt, _MAX_SLEEP_S)

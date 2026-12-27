"""Thin Groq client: JSON-mode calls, retries with backoff, token + cost accounting."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from groq import APIConnectionError, APIStatusError, Groq, RateLimitError

from athleteos.config import Settings
from athleteos.log import get_logger

log = get_logger("llm")


class LLMError(RuntimeError):
    """Raised when the provider fails after retries. Message is safe to show users."""


class JSONGenerationError(LLMError):
    """The provider could not produce valid JSON (e.g. the model refused)."""


@dataclass
class Usage:
    calls: list[dict[str, Any]] = field(default_factory=list)
    throttle_s: float = 0.0  # time spent waiting on provider rate limits (not our latency)

    def add(self, step: str, model: str, prompt: int, completion: int, latency: float, cost: float) -> None:
        self.calls.append({
            "step": step, "model": model, "prompt_tokens": prompt,
            "completion_tokens": completion, "latency_s": round(latency, 3), "cost_usd": cost,
        })

    @property
    def total_tokens(self) -> int:
        return sum(c["prompt_tokens"] + c["completion_tokens"] for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return round(sum(c["cost_usd"] for c in self.calls), 6)


class LLM:
    def __init__(self, settings: Settings, client: Groq | None = None):
        self.s = settings
        # Without a key the app still boots (health, UI, search); LLM calls fail with a clear message.
        if client is None and settings.groq_api_key:
            client = Groq(api_key=settings.groq_api_key, timeout=settings.llm_timeout_s, max_retries=0)
        self.client = client

    def _cost(self, model: str, prompt: int, completion: int) -> float:
        p_in, p_out = self.s.price_per_m.get(model, (0.0, 0.0))
        return round((prompt * p_in + completion * p_out) / 1_000_000, 8)

    def _call(self, step: str, usage: Usage | None, **kwargs: Any):
        if self.client is None:
            raise LLMError("The assistant is not configured yet (missing GROQ_API_KEY).")
        delay = 1.0
        for attempt in range(self.s.llm_max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except (RateLimitError, APIConnectionError) as e:
                wait = delay
                if isinstance(e, RateLimitError):
                    try:
                        wait = max(wait, float(e.response.headers.get("retry-after", wait)))
                    except (TypeError, ValueError):
                        pass
                if attempt == self.s.llm_max_retries or wait > self.s.llm_max_wait_s:
                    log.error("llm failed", extra={"data": {"step": step, "error": str(e)[:300]}})
                    raise LLMError("The language model is busy right now. Please try again shortly.") from e
                log.warning("llm retry", extra={"data": {"step": step, "wait_s": wait, "error": str(e)[:200]}})
                time.sleep(wait)
                if usage is not None:
                    usage.throttle_s += wait
                delay *= 2
                continue
            except APIStatusError as e:
                if e.status_code == 400 and "json_validate_failed" in str(e):
                    raise JSONGenerationError("The language model returned an invalid response.") from e
                log.error("llm status error", extra={"data": {"step": step, "status": e.status_code, "error": str(e)}})
                if 500 <= e.status_code < 600 and attempt < self.s.llm_max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError("The language model request failed.") from e
            latency = time.perf_counter() - start
            u = resp.usage
            p, c = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
            if usage is not None:
                usage.add(step, kwargs["model"], p, c, latency, self._cost(kwargs["model"], p, c))
            return resp
        raise LLMError("unreachable")  # pragma: no cover

    def json(
        self,
        step: str,
        system: str,
        user: str,
        *,
        model: str | None = None,
        max_tokens: int = 800,
        usage: Usage | None = None,
    ) -> dict[str, Any]:
        """Call the model in JSON mode and parse the object. One repair attempt on bad JSON."""
        model = model or self.s.fast_model
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(2):
            try:
                resp = self._call(
                    step, usage, model=model, messages=messages, temperature=0,
                    response_format={"type": "json_object"}, max_completion_tokens=max_tokens,
                    reasoning_effort="low",
                )
            except JSONGenerationError:
                messages = messages[:2] + [{"role": "user", "content": "Reply with only a valid JSON object."}]
                continue
            text = resp.choices[0].message.content or ""
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "That was not a valid JSON object. Reply with only the JSON object."},
            ]
        raise JSONGenerationError("The language model returned an invalid response.")

    def injection_score(self, text: str, usage: Usage | None = None) -> float:
        """Probability (0-1) that the text is a prompt-injection / jailbreak attempt."""
        resp = self._call(
            "guard", usage, model=self.s.guard_model, messages=[{"role": "user", "content": text}]
        )
        try:
            return float((resp.choices[0].message.content or "0").strip())
        except ValueError:
            return 0.0

"""LLM client for Groq or Gemini: JSON-mode calls, retries with backoff, token + cost accounting.

Groq uses its own SDK. Gemini is called through Google's OpenAI-compatible endpoint with the
`openai` SDK. Both expose the same chat-completions shape, so the rest of the app is provider-agnostic.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import groq
import openai

from athleteos.config import Settings
from athleteos.log import get_logger

log = get_logger("llm")

_RATE_LIMIT = (groq.RateLimitError, openai.RateLimitError)
_CONNECTION = (groq.APIConnectionError, openai.APIConnectionError)
_STATUS = (groq.APIStatusError, openai.APIStatusError)
_TIMEOUT = (groq.APITimeoutError, openai.APITimeoutError)
MODEL_COOLDOWN_S = 300.0  # skip a model that just failed with 5xx/timeout for this long

GROQ_DEFAULTS = {
    "answer": "openai/gpt-oss-120b",
    "fast": "openai/gpt-oss-20b",
    "guard": "meta-llama/llama-prompt-guard-2-86m",
}
# Used only if model discovery fails. Discovery normally picks the newest stable Flash models.
GEMINI_FALLBACK = {"answer": "gemini-3.8-flash", "fast": "gemini-3.5-flash-lite"}

# Optional request parameters some models reject; dropped automatically when the provider says so.
_OPTIONAL_PARAMS = ("reasoning_effort", "response_format", "max_completion_tokens", "temperature")


class LLMError(RuntimeError):
    """Raised when the provider fails after retries. Message is safe to show users."""


class JSONGenerationError(LLMError):
    """The provider could not produce valid JSON (e.g. the model refused)."""


class ModelUnavailable(LLMError):
    """The model is overloaded, erroring (5xx) or timing out. Another model may still work."""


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


def select_gemini_models(model_ids: list[str]) -> dict[str, str]:
    """Pick the newest stable `gemini-X.Y-flash` (answers) and `-flash-lite` (routing/SQL) models.

    Preview, experimental, audio, image and live variants are ignored on purpose.
    """
    pattern = re.compile(r"^gemini-(\d+(?:\.\d+)?)-flash(-lite)?$")
    best: dict[str, tuple[float, str]] = {}
    for raw in model_ids:
        mid = raw.removeprefix("models/")
        m = pattern.match(mid)
        if not m:
            continue
        kind = "fast" if m.group(2) else "answer"
        version = float(m.group(1))
        if kind not in best or version > best[kind][0]:
            best[kind] = (version, mid)
    answer = best.get("answer", (0, GEMINI_FALLBACK["answer"]))[1]
    fast = best.get("fast", (0, ""))[1] or answer
    return {"answer": answer, "fast": fast}


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating ```json fences or prose around it."""
    text = text.strip()
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1))
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


class LLM:
    def __init__(self, settings: Settings, client: Any | None = None):
        self.s = settings
        self.provider = settings.active_provider
        # Without a key the app still boots (health, UI, search); LLM calls fail with a clear message.
        if client is None and settings.api_key:
            if self.provider == "groq":
                client = groq.Groq(api_key=settings.api_key, timeout=settings.llm_timeout_s, max_retries=0)
            else:
                client = openai.OpenAI(
                    api_key=settings.api_key, base_url=settings.gemini_base_url,
                    timeout=settings.llm_timeout_s, max_retries=0,
                )
        self.client = client
        self._unsupported: dict[str, set[str]] = {}  # model -> params the provider rejected
        self._cooldown: dict[str, float] = {}  # model -> monotonic time until which it is skipped
        self._resolve_models()

    # ------------------------------------------------------------------ setup

    def _resolve_models(self) -> None:
        s = self.s
        if self.provider == "groq":
            s.answer_model = s.answer_model or GROQ_DEFAULTS["answer"]
            s.fast_model = s.fast_model or GROQ_DEFAULTS["fast"]
            s.guard_model = s.guard_model or GROQ_DEFAULTS["guard"]
            return
        if not (s.answer_model and s.fast_model):
            chosen = dict(GEMINI_FALLBACK)
            if self.client is not None:
                try:
                    ids = [m.id for m in self.client.models.list()]
                    chosen = select_gemini_models(ids)
                    log.info("gemini models discovered", extra={"data": {**chosen, "available": len(ids)}})
                except Exception as e:  # noqa: BLE001 - discovery is best-effort
                    log.warning("gemini model discovery failed; using fallback",
                                extra={"data": {"error": str(e)[:200], **chosen}})
            s.answer_model = s.answer_model or chosen["answer"]
            s.fast_model = s.fast_model or chosen["fast"]

    @property
    def configured(self) -> bool:
        return self.client is not None

    def _cost(self, model: str, prompt: int, completion: int) -> float:
        p_in, p_out = self.s.price_per_m.get(model, (0.0, 0.0))
        return round((prompt * p_in + completion * p_out) / 1_000_000, 8)

    # ------------------------------------------------------------------ calls

    def _call(self, step: str, usage: Usage | None, **kwargs: Any):
        if self.client is None:
            raise LLMError("The assistant is not configured yet (missing GROQ_API_KEY or GEMINI_API_KEY).")
        model = kwargs["model"]
        delay = 1.0
        attempt = 0
        while attempt <= self.s.llm_max_retries:
            for p in self._unsupported.get(model, ()):
                kwargs.pop(p, None)
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except _TIMEOUT as e:
                # A timeout already cost llm_timeout_s; retrying the same model rarely helps.
                log.warning("llm timeout", extra={"data": {"step": step, "model": model}})
                raise ModelUnavailable("The language model timed out.") from e
            except _RATE_LIMIT + _CONNECTION as e:
                wait = delay
                if isinstance(e, _RATE_LIMIT):
                    try:
                        wait = max(wait, float(e.response.headers.get("retry-after", wait)))
                    except (TypeError, ValueError, AttributeError):
                        pass
                if attempt == self.s.llm_max_retries or wait > self.s.llm_max_wait_s:
                    log.error("llm failed", extra={"data": {"step": step, "error": str(e)[:300]}})
                    raise LLMError("The language model is busy right now. Please try again shortly.") from e
                log.warning("llm retry", extra={"data": {"step": step, "wait_s": wait, "error": str(e)[:200]}})
                time.sleep(wait)
                if usage is not None:
                    usage.throttle_s += wait
                delay *= 2
                attempt += 1
                continue
            except _STATUS as e:
                msg = str(e)
                if e.status_code == 400 and "json_validate_failed" in msg:
                    raise JSONGenerationError("The language model returned an invalid response.") from e
                rejected = [p for p in _OPTIONAL_PARAMS if p in kwargs and p in msg]
                if e.status_code == 400 and rejected:
                    # e.g. a model without reasoning controls: drop the parameter and retry (not an attempt)
                    self._unsupported.setdefault(model, set()).update(rejected)
                    log.warning("dropping unsupported params", extra={"data": {"model": model, "params": rejected}})
                    continue
                log.error("llm status error",
                          extra={"data": {"step": step, "status": e.status_code, "error": msg[:300]}})
                if 500 <= e.status_code < 600:
                    if attempt < 1:  # one quick retry, then let the caller fail over to another model
                        time.sleep(delay)
                        delay *= 2
                        attempt += 1
                        continue
                    raise ModelUnavailable("The language model is temporarily unavailable.") from e
                if e.status_code in (401, 403):
                    raise LLMError("The language model rejected the API key. Check the key set on the server.") from e
                if e.status_code == 404:
                    raise LLMError(f"The language model '{model}' is not available from the provider.") from e
                raise LLMError("The language model request failed.") from e
            latency = time.perf_counter() - start
            u = resp.usage
            p, c = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            if usage is not None:
                usage.add(step, model, p, c, latency, self._cost(model, p, c))
            return resp
        raise LLMError("The language model request failed.")  # pragma: no cover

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
        # Failover chain: requested model, then the fast model. Models in cooldown are skipped.
        chain = list(dict.fromkeys([model, self.s.fast_model]))
        now = time.monotonic()
        available = [m for m in chain if self._cooldown.get(m, 0) <= now] or chain[-1:]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        token_param = "max_completion_tokens" if self.provider == "groq" else "max_tokens"
        for _ in range(2):
            try:
                resp = None
                for i, m in enumerate(available):
                    try:
                        resp = self._call(
                            step, usage, model=m, messages=list(messages), temperature=0,
                            response_format={"type": "json_object"}, reasoning_effort="low",
                            **{token_param: max_tokens},
                        )
                        break
                    except ModelUnavailable:
                        self._cooldown[m] = time.monotonic() + MODEL_COOLDOWN_S
                        if i == len(available) - 1:
                            raise
                        log.warning("model failover", extra={"data": {"step": step, "from": m,
                                                                      "to": available[i + 1]}})
            except JSONGenerationError:
                messages = messages[:2] + [{"role": "user", "content": "Reply with only a valid JSON object."}]
                continue
            text = resp.choices[0].message.content or ""
            data = parse_json_object(text)
            if data is not None:
                return data
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "That was not a valid JSON object. Reply with only the JSON object."},
            ]
        raise JSONGenerationError("The language model returned an invalid response.")

    @property
    def has_guard_model(self) -> bool:
        return bool(self.s.guard_model)

    def injection_score(self, text: str, usage: Usage | None = None) -> float:
        """Probability (0-1) from the dedicated classifier that the text is a prompt-injection attempt."""
        resp = self._call(
            "guard", usage, model=self.s.guard_model, messages=[{"role": "user", "content": text}]
        )
        try:
            return float((resp.choices[0].message.content or "0").strip())
        except ValueError:
            return 0.0

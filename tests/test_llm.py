"""Provider selection, Gemini model discovery and request robustness (no network)."""

from types import SimpleNamespace

import httpx
import openai

from athleteos.config import Settings
from athleteos.llm import LLM, parse_json_object, select_gemini_models


def make_settings(**kw) -> Settings:
    base = {"groq_api_key": "", "gemini_api_key": ""}
    return Settings(_env_file=None, **{**base, **kw})


def test_provider_auto_detection():
    assert make_settings(groq_api_key="g").active_provider == "groq"
    assert make_settings(gemini_api_key="k").active_provider == "gemini"
    assert make_settings(groq_api_key="g", gemini_api_key="k", provider="gemini").api_key == "k"
    assert make_settings().api_key == ""


def test_select_gemini_models_picks_newest_stable_flash():
    ids = ["models/gemini-3.5-flash", "models/gemini-3.8-flash", "models/gemini-3.9-flash-preview-11-2026",
           "models/gemini-3.5-flash-lite", "models/gemini-3.6-flash-lite", "models/gemini-3.8-pro",
           "models/gemini-3.8-flash-image", "models/text-embedding-005"]
    assert select_gemini_models(ids) == {"answer": "gemini-3.8-flash", "fast": "gemini-3.6-flash-lite"}
    assert select_gemini_models(["gemini-4-flash"]) == {"answer": "gemini-4-flash", "fast": "gemini-4-flash"}


def test_parse_json_object_tolerates_fences_and_prose():
    assert parse_json_object('```json\n{"route": "sql"}\n```') == {"route": "sql"}
    assert parse_json_object('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse_json_object("no json here") is None


class FakeChat:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(dict(kwargs))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def ok(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def bad_request(msg):
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return openai.BadRequestError(msg, response=resp, body=None)


def gemini_client(outcomes, model_ids=("models/gemini-3.8-flash", "models/gemini-3.5-flash-lite")):
    chat = FakeChat(outcomes)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=chat),
        models=SimpleNamespace(list=lambda: [SimpleNamespace(id=i) for i in model_ids]),
    )
    return client, chat


def test_gemini_discovery_and_unsupported_param_is_dropped():
    s = make_settings(gemini_api_key="k")
    client, chat = gemini_client([bad_request("Unknown name \"reasoning_effort\": Cannot find field."),
                                  ok('{"route": "search"}'), ok('{"route": "sql"}')])
    llm = LLM(s, client=client)
    assert (s.answer_model, s.fast_model, s.guard_model) == ("gemini-3.8-flash", "gemini-3.5-flash-lite", "")
    assert not llm.has_guard_model
    assert llm.json("route", "sys", "q") == {"route": "search"}
    assert "reasoning_effort" in chat.kwargs[0] and "reasoning_effort" not in chat.kwargs[1]
    assert "max_tokens" in chat.kwargs[1]  # OpenAI-compatible token parameter for Gemini
    llm.json("route", "sys", "q2")
    assert "reasoning_effort" not in chat.kwargs[2]  # remembered per model


def test_groq_defaults_unchanged():
    s = make_settings(groq_api_key="g")
    LLM(s, client=SimpleNamespace())
    assert s.answer_model == "openai/gpt-oss-120b" and s.guard_model.startswith("meta-llama/")


def server_error(code=503):
    resp = httpx.Response(code, request=httpx.Request("POST", "https://example.test"))
    return openai.InternalServerError("overloaded", response=resp, body=None)


def test_answer_model_fails_over_to_fast_model_and_cools_down(monkeypatch):
    monkeypatch.setattr("athleteos.llm.time.sleep", lambda s: None)
    s = make_settings(gemini_api_key="k")
    client, chat = gemini_client([server_error(), server_error(),  # answer model: 503 twice
                                  ok('{"answer": "fine"}'),          # fast model succeeds
                                  ok('{"answer": "again"}')])        # next call skips answer model
    llm = LLM(s, client=client)
    assert llm.json("answer", "sys", "q", model=s.answer_model) == {"answer": "fine"}
    assert [k["model"] for k in chat.kwargs] == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert llm.json("answer", "sys", "q", model=s.answer_model) == {"answer": "again"}
    assert chat.kwargs[-1]["model"] == "gemini-3.5-flash-lite"  # answer model is in cooldown


def test_timeout_fails_over_immediately():
    s = make_settings(gemini_api_key="k")
    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    client, chat = gemini_client([timeout, ok('{"ok": true}')])
    llm = LLM(s, client=client)
    assert llm.json("answer", "sys", "q", model=s.answer_model) == {"ok": True}
    assert [k["model"] for k in chat.kwargs] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_all_models_down_raises_friendly_error(monkeypatch):
    monkeypatch.setattr("athleteos.llm.time.sleep", lambda s: None)
    from athleteos.llm import ModelUnavailable
    s = make_settings(gemini_api_key="k")
    client, _ = gemini_client([server_error()] * 4)
    llm = LLM(s, client=client)
    try:
        llm.json("answer", "sys", "q", model=s.answer_model)
    except ModelUnavailable as e:
        assert "temporarily unavailable" in str(e)
    else:
        raise AssertionError("expected ModelUnavailable")

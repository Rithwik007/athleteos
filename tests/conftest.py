from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from athleteos.config import PROJECT_ROOT, Settings
from athleteos.data.ingest import build_database, load_dataset
from athleteos.llm import LLMError


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    return PROJECT_ROOT / "data" / "raw"


@pytest.fixture
def settings(tmp_path: Path, raw_dir: Path) -> Settings:
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    return Settings(
        _env_file=None,  # never pick up real keys from .env in tests
        groq_api_key="test-key", gemini_api_key="", raw_data_dir=raw, var_dir=tmp_path / "var",
        model_cache_dir=PROJECT_ROOT / "var" / "models", guard_enabled=True,
    )


@pytest.fixture
def db(settings: Settings):
    ds = load_dataset(settings.raw_data_dir)
    build_database(ds, settings.db_path)
    return ds


class FakeLLM:
    """Scripted stand-in for the Groq client: responses are queued per step name."""

    has_guard_model = True

    def __init__(self, script: dict[str, list[Any]] | None = None, injection: float = 0.0):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.injection = injection
        self.calls: list[tuple[str, str]] = []

    def json(self, step: str, system: str, user: str, **_: Any) -> dict[str, Any]:
        self.calls.append((step, user))
        queue = self.script.get(step)
        if not queue:
            raise AssertionError(f"unexpected LLM call for step {step!r}")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def injection_score(self, text: str, usage: Any = None) -> float:
        if isinstance(self.injection, Exception):
            raise self.injection
        return self.injection


@pytest.fixture
def fake_llm_cls():
    return FakeLLM


@pytest.fixture
def llm_error():
    return LLMError("The language model is busy right now. Please try again shortly.")

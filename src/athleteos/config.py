"""Typed application settings. Every value can be overridden with an ATHLETEOS_* env var."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ATHLETEOS_HOME lets an installed (non-editable) package find data/, var/ and evals/ (e.g. /app in Docker).
PROJECT_ROOT = Path(os.environ.get("ATHLETEOS_HOME") or Path(__file__).resolve().parents[2])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ATHLETEOS_",
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    # Provider. "auto" picks Groq if GROQ_API_KEY is set, otherwise Gemini if GEMINI_API_KEY is set.
    provider: Literal["auto", "groq", "gemini"] = "auto"
    groq_api_key: str = Field(default="", validation_alias=AliasChoices("GROQ_API_KEY", "ATHLETEOS_GROQ_API_KEY"))
    gemini_api_key: str = Field(
        default="", validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY", "ATHLETEOS_GEMINI_API_KEY")
    )
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Empty = provider default. For Gemini the newest stable Flash / Flash-Lite models are discovered at
    # startup from the provider's model list, so a retired model name can't silently break the app.
    answer_model: str = ""
    fast_model: str = ""
    guard_model: str = ""  # dedicated injection classifier (Groq: Llama Prompt Guard 2). Empty on Gemini.
    guard_enabled: bool = True
    guard_threshold: float = 0.8
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3
    llm_max_wait_s: float = 20.0  # give up instead of making a user wait longer than this

    # Estimated USD per 1M tokens (input, output). Update from the provider's pricing page.
    price_per_m: dict[str, tuple[float, float]] = {
        "openai/gpt-oss-120b": (0.15, 0.60),
        "openai/gpt-oss-20b": (0.075, 0.30),
        "meta-llama/llama-prompt-guard-2-86m": (0.04, 0.04),
    }

    # Paths
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    var_dir: Path = PROJECT_ROOT / "var"
    model_cache_dir: Path = PROJECT_ROOT / "var" / "models"

    # Retrieval
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    collection: str = "athletes"
    prefetch_k: int = 30  # candidates per retriever before fusion
    rerank_candidates: int = 12  # fused candidates sent to the cross-encoder (CPU cost driver)
    top_k: int = 5
    rerank_threshold: float = 0.0  # ms-marco logits: > 0 means "relevant"
    onnx_threads: int | None = None  # set 1 on small instances: ~100 MB less RAM, slightly slower
    qdrant_url: str = ""  # empty = embedded local storage under var/qdrant

    # SQL tool
    sql_row_limit: int = 200

    # API
    max_question_chars: int = 500
    rate_limit_per_minute: int = 20
    answer_cache_ttl_s: float = 3600.0
    cors_origins: list[str] = []
    trust_proxy: bool = False  # set true behind a reverse proxy so rate limits use X-Forwarded-For

    # Telemetry
    langfuse_public_key: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", validation_alias="LANGFUSE_HOST")

    @property
    def active_provider(self) -> str:
        if self.provider != "auto":
            return self.provider
        if self.groq_api_key:
            return "groq"
        return "gemini" if self.gemini_api_key else "groq"

    @property
    def api_key(self) -> str:
        return self.groq_api_key if self.active_provider == "groq" else self.gemini_api_key

    @property
    def db_path(self) -> Path:
        return self.var_dir / "athletes.db"

    @property
    def qdrant_path(self) -> Path:
        return self.var_dir / "qdrant"

    @property
    def traces_path(self) -> Path:
        return self.var_dir / "traces.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()

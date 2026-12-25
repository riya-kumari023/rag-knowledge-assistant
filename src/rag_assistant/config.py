"""Runtime settings, read from environment variables, with defaults that work on a laptop CPU."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _env_optional(name: str) -> str | None:
    # Whitespace around a value is never meant: a key pasted into a dashboard often brings a
    # trailing newline, which makes every request to the LLM fail before it is sent.
    return os.environ.get(name, "").strip() or None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, not {raw!r}") from None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, not {raw!r}") from None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if not raw:
        return default
    if raw.strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, not {raw!r}")


def _env_json_object(name: str) -> dict[str, Any]:
    raw = os.environ.get(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a JSON object: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object, not {type(value).__name__}")
    return value


def _env_list(name: str, separator: str = ",") -> tuple[str, ...]:
    raw = os.environ.get(name) or ""
    return tuple(item.strip() for item in raw.split(separator) if item.strip())


@dataclass(frozen=True)
class Settings:
    # --- retrieval -------------------------------------------------------------------------
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", "storage/index")))
    model_cache_dir: Path = field(
        default_factory=lambda: Path(_env("RAG_MODEL_CACHE", "storage/models"))
    )
    dense_model: str = field(
        default_factory=lambda: _env("RAG_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
    )
    rerank_model: str = field(
        default_factory=lambda: _env("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    )
    # Empty means Qdrant runs embedded, on disk under index_dir; set a URL to use a Qdrant server.
    qdrant_url: str | None = field(default_factory=lambda: _env_optional("QDRANT_URL"))
    qdrant_api_key: str | None = field(default_factory=lambda: _env_optional("QDRANT_API_KEY"))
    chunk_words: int = field(default_factory=lambda: _env_int("RAG_CHUNK_WORDS", 250))
    overlap_words: int = field(default_factory=lambda: _env_int("RAG_OVERLAP_WORDS", 50))
    # ONNX Runtime threads for the embedding model; empty lets ONNX Runtime decide.
    embed_threads: int | None = field(
        default_factory=lambda: _env_int("RAG_EMBED_THREADS", 0) or None
    )

    # --- answer generation (any OpenAI-compatible chat API: Ollama, Groq, vLLM, ...) -------
    # Empty base URL means no language model: answers are extracted from the passages.
    llm_base_url: str | None = field(default_factory=lambda: _env_optional("RAG_LLM_BASE_URL"))
    llm_model: str | None = field(default_factory=lambda: _env_optional("RAG_LLM_MODEL"))
    llm_api_key: str | None = field(default_factory=lambda: _env_optional("RAG_LLM_API_KEY"))
    llm_timeout: float = field(default_factory=lambda: _env_float("RAG_LLM_TIMEOUT", 60.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("RAG_LLM_MAX_TOKENS", 800))
    llm_temperature: float = field(default_factory=lambda: _env_float("RAG_LLM_TEMPERATURE", 0.1))
    # Retries after a rate limit (429), a server error (5xx) or a failed connection, before
    # any text arrives; free hosted models are often briefly overloaded.
    llm_max_retries: int = field(default_factory=lambda: _env_int("RAG_LLM_MAX_RETRIES", 2))
    # Seconds, across retries, for the model to start answering before the answer falls back
    # to extraction (0: no limit beyond RAG_LLM_TIMEOUT and the retries).
    llm_start_timeout: float = field(
        default_factory=lambda: _env_float("RAG_LLM_START_TIMEOUT", 0.0)
    )
    # Extra fields for the request body, e.g. {"reasoning_effort": "low"}.
    llm_extra: dict[str, Any] = field(default_factory=lambda: _env_json_object("RAG_LLM_EXTRA"))
    answer_passages: int = field(default_factory=lambda: _env_int("RAG_ANSWER_PASSAGES", 5))
    # Finished answers kept in memory, so repeated questions are answered at once (0: off).
    answer_cache_size: int = field(default_factory=lambda: _env_int("RAG_ANSWER_CACHE_SIZE", 256))
    answer_cache_ttl: float = field(
        default_factory=lambda: _env_float("RAG_ANSWER_CACHE_TTL", 3600.0)
    )

    # --- web service -------------------------------------------------------------------------
    # Uploading and deleting documents needs this token; unset, those endpoints are disabled.
    admin_token: str | None = field(default_factory=lambda: _env_optional("RAG_ADMIN_TOKEN"))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("RAG_RATE_LIMIT", 20))
    global_rate_limit_per_minute: int = field(
        default_factory=lambda: _env_int("RAG_GLOBAL_RATE_LIMIT", 120)
    )
    # Where the client's address comes from, for per-client rate limits. Headers set by a proxy
    # you trust (e.g. "True-Client-IP,CF-Connecting-IP" behind Cloudflare) win, first present
    # first; otherwise the X-Forwarded-For entry added by the last of proxy_hops proxies; else
    # the connecting address.
    client_ip_headers: tuple[str, ...] = field(
        default_factory=lambda: _env_list("RAG_CLIENT_IP_HEADER")
    )
    proxy_hops: int = field(default_factory=lambda: _env_int("RAG_PROXY_HOPS", 0))
    cors_origins: tuple[str, ...] = field(default_factory=lambda: _env_list("RAG_CORS_ORIGINS"))
    frame_ancestors: str = field(default_factory=lambda: _env("RAG_FRAME_ANCESTORS", "'self'"))
    max_upload_mb: int = field(default_factory=lambda: _env_int("RAG_MAX_UPLOAD_MB", 10))
    allow_rerank: bool = field(default_factory=lambda: _env_bool("RAG_ALLOW_RERANK", False))
    log_format: str = field(default_factory=lambda: _env("RAG_LOG_FORMAT", "text"))
    log_level: str = field(default_factory=lambda: _env("RAG_LOG_LEVEL", "INFO"))
    # Shown in the web page: what the index holds, and questions to try.
    corpus_name: str = field(default_factory=lambda: _env("RAG_CORPUS_NAME", "your documents"))
    example_questions: tuple[str, ...] = field(
        default_factory=lambda: _env_list("RAG_EXAMPLE_QUESTIONS", "|")
    )

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)

    def validate(self) -> None:
        """Fail at startup, with a clear message, on settings that would fail later."""
        if self.llm_base_url and not self.llm_model:
            raise ValueError("RAG_LLM_BASE_URL is set, so RAG_LLM_MODEL must be set too")
        if self.llm_start_timeout < 0:
            raise ValueError("RAG_LLM_START_TIMEOUT cannot be negative")
        if not 0 <= self.llm_max_retries <= 10:
            raise ValueError("RAG_LLM_MAX_RETRIES must be between 0 and 10")
        if self.answer_cache_size < 0 or self.answer_cache_ttl < 0:
            raise ValueError("RAG_ANSWER_CACHE_SIZE and RAG_ANSWER_CACHE_TTL cannot be negative")
        if not 1 <= self.answer_passages <= 20:
            raise ValueError("RAG_ANSWER_PASSAGES must be between 1 and 20")
        if self.log_format not in {"text", "json"}:
            raise ValueError("RAG_LOG_FORMAT must be text or json")
        if self.max_upload_mb < 1:
            raise ValueError("RAG_MAX_UPLOAD_MB must be at least 1")
        if self.proxy_hops < 0:
            raise ValueError("RAG_PROXY_HOPS cannot be negative")

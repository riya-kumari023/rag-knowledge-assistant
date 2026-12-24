"""Runtime settings, read from environment variables, with defaults that work on a laptop CPU."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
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
    qdrant_url: str | None = field(default_factory=lambda: os.environ.get("QDRANT_URL") or None)
    chunk_words: int = field(default_factory=lambda: int(_env("RAG_CHUNK_WORDS", "250")))
    overlap_words: int = field(default_factory=lambda: int(_env("RAG_OVERLAP_WORDS", "50")))

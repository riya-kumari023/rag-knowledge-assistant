"""Cross-encoder reranking: reads the query and a passage together, so it judges relevance more
precisely than comparing two separately computed embeddings, at a higher cost per passage."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        cache_dir: Path | None = None,
        batch_size: int = 32,
        threads: int | None = None,
    ):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self.batch_size = batch_size
        self._model = TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads,
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.rerank(query, list(texts), batch_size=self.batch_size)
        return [float(s) for s in scores]

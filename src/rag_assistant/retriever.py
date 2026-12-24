"""Search modes: BM25, dense, or hybrid (reciprocal rank fusion), each optionally reranked."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .documents import Chunk
from .index import HybridIndex
from .rerank import Reranker

MODES = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Merge ranked lists of ids. Each list adds 1 / (k + rank) to an id's score, rank from 1.

    RRF looks only at ranks, so BM25 scores and cosine similarities never have to be put on
    one scale. k = 60 is the value from the original paper (Cormack et al., 2009).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def unique_documents(hits: Sequence[Hit]) -> list[Hit]:
    """Keep only the best-ranked chunk of each document."""
    seen: set[str] = set()
    unique = []
    for hit in hits:
        if hit.chunk.doc_id not in seen:
            seen.add(hit.chunk.doc_id)
            unique.append(hit)
    return unique


class Retriever:
    def __init__(
        self,
        index: HybridIndex,
        reranker: Reranker | None = None,
        candidates: int = 100,
        rerank_depth: int = 30,
        rrf_k: int = 60,
    ):
        self.index = index
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_depth = rerank_depth
        self.rrf_k = rrf_k

    def search(
        self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = False
    ) -> list[Hit]:
        """Return the k best chunks for query.

        With rerank, the cross-encoder reorders the first rerank_depth results; any results after
        those keep their first-stage order (and first-stage scores) behind the reranked ones.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if rerank and self.reranker is None:
            raise ValueError("rerank=True needs a reranker")
        depth = max(k, self.rerank_depth) if rerank else k

        if mode == "bm25":
            hits = [Hit(c, s) for c, s in self.index.lexical_search(query, depth)]
        elif mode == "dense":
            hits = [Hit(c, s) for c, s in self.index.dense_search(query, depth)]
        else:
            hits = self._hybrid(query, depth)
        if rerank:
            hits = self._rerank(query, hits)
        return hits[:k]

    def _hybrid(self, query: str, depth: int) -> list[Hit]:
        per_leg = max(depth, self.candidates)
        lexical = self.index.lexical_search(query, per_leg)
        dense = self.index.dense_search(query, per_leg)
        chunks = {c.id: c for c, _ in lexical} | {c.id: c for c, _ in dense}
        fused = reciprocal_rank_fusion(
            [[c.id for c, _ in lexical], [c.id for c, _ in dense]], k=self.rrf_k
        )
        return [Hit(chunks[chunk_id], score) for chunk_id, score in fused[:depth]]

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        head, tail = hits[: self.rerank_depth], hits[self.rerank_depth :]
        scores = self.reranker.score(query, [h.chunk.embedding_text() for h in head])
        reranked = sorted(
            (Hit(h.chunk, s) for h, s in zip(head, scores, strict=True)),
            key=lambda hit: hit.score,
            reverse=True,
        )
        return reranked + tail

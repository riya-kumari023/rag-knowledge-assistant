"""Run retrieval configurations over a BEIR dataset and report quality and latency."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..retriever import Retriever, unique_documents
from .beir import BeirDataset
from .metrics import mrr_at_k, ndcg_at_k, recall_at_k


@dataclass(frozen=True)
class Run:
    mode: str
    rerank: bool = False

    @property
    def name(self) -> str:
        return f"{self.mode}+rerank" if self.rerank else self.mode

    @classmethod
    def parse(cls, text: str) -> Run:
        mode, _, suffix = text.strip().partition("+")
        if suffix not in ("", "rerank"):
            raise ValueError(f"unknown run {text!r}: use MODE or MODE+rerank")
        return cls(mode=mode, rerank=suffix == "rerank")


def evaluate(
    retriever: Retriever,
    dataset: BeirDataset,
    runs: Sequence[Run],
    depth: int = 100,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[dict]:
    """Score each run on every query. Chunks are collapsed to documents, since BEIR judges
    documents. Latency is wall time per query, one query at a time, as a user would send them."""
    results = []
    for run in runs:
        first_query = next(iter(dataset.queries.values()))
        retriever.search(first_query, k=depth, mode=run.mode, rerank=run.rerank)  # warm-up

        ndcg, recall10, mrr, recall100, latencies = [], [], [], [], []
        for n, (qid, text) in enumerate(dataset.queries.items(), start=1):
            start = time.perf_counter()
            hits = retriever.search(text, k=depth, mode=run.mode, rerank=run.rerank)
            latencies.append((time.perf_counter() - start) * 1000)
            ranked = [hit.chunk.doc_id for hit in unique_documents(hits)]
            judged = dataset.qrels[qid]
            ndcg.append(ndcg_at_k(ranked, judged, 10))
            recall10.append(recall_at_k(ranked, judged, 10))
            mrr.append(mrr_at_k(ranked, judged, 10))
            recall100.append(recall_at_k(ranked, judged, 100))
            if progress:
                progress(run.name, n, len(dataset.queries))

        results.append(
            {
                "run": run.name,
                "ndcg@10": round(statistics.fmean(ndcg), 4),
                "recall@10": round(statistics.fmean(recall10), 4),
                "mrr@10": round(statistics.fmean(mrr), 4),
                "recall@100": round(statistics.fmean(recall100), 4),
                "latency_ms_p50": round(float(np.percentile(latencies, 50)), 1),
                "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1),
                "queries": len(dataset.queries),
            }
        )
    return results


def markdown_table(results: Sequence[dict]) -> str:
    lines = [
        "| Run | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['run']} | {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} "
            f"| {r['recall@100']:.3f} | {r['latency_ms_p50']:.0f} | {r['latency_ms_p95']:.0f} |"
        )
    return "\n".join(lines)

import pytest

from rag_assistant.documents import Chunk
from rag_assistant.retriever import Hit, Retriever, reciprocal_rank_fusion, unique_documents


def test_rrf_rewards_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_includes_items_from_only_one_list():
    fused = dict(reciprocal_rank_fusion([["a"], ["b"]], k=60))
    assert fused == {"a": pytest.approx(1 / 61), "b": pytest.approx(1 / 61)}


def test_unique_documents_keeps_best_chunk_per_document():
    hits = [
        Hit(Chunk(f"{d}#{p}", d, "t", position=p), 1.0)
        for d, p in [("x", 0), ("y", 0), ("x", 1), ("z", 0)]
    ]
    assert [h.chunk.id for h in unique_documents(hits)] == ["x#0", "y#0", "z#0"]


class ReverseLengthReranker:
    """Scores shorter passages higher, so reranking visibly reorders results."""

    name = "fake"

    def score(self, query, texts):
        return [-float(len(t)) for t in texts]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_storm_document(index, mode):
    hits = Retriever(index).search("thunderstorm lightning charge", k=2, mode=mode)
    assert hits[0].chunk.doc_id == "storms"


def test_rerank_reorders_head_and_keeps_tail(index):
    retriever = Retriever(index, ReverseLengthReranker(), rerank_depth=2)
    plain = retriever.search("storms", k=4, mode="hybrid")
    reranked = retriever.search("storms", k=4, mode="hybrid", rerank=True)
    head = sorted(plain[:2], key=lambda h: len(h.chunk.embedding_text()))
    assert [h.chunk.id for h in reranked[:2]] == [h.chunk.id for h in head]
    assert [h.chunk.id for h in reranked[2:]] == [h.chunk.id for h in plain[2:]]


def test_bad_arguments_are_rejected(index):
    with pytest.raises(ValueError):
        Retriever(index).search("q", mode="fuzzy")
    with pytest.raises(ValueError):
        Retriever(index).search("q", rerank=True)

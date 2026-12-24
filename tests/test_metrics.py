import math

import pytest

from rag_assistant.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k

QRELS = {"a": 1, "b": 1}


def test_perfect_ranking():
    assert ndcg_at_k(["a", "b", "x"], QRELS, 10) == pytest.approx(1.0)
    assert recall_at_k(["a", "b"], QRELS, 10) == 1.0
    assert mrr_at_k(["a", "b"], QRELS, 10) == 1.0


def test_ndcg_matches_hand_computation():
    # relevant docs at ranks 2 and 3: DCG = 1/log2(3) + 1/log2(4); ideal = 1 + 1/log2(3)
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "b"], QRELS, 10) == pytest.approx(expected)


def test_cutoff_is_respected():
    ranked = ["x", "y", "a", "b"]
    assert recall_at_k(ranked, QRELS, 2) == 0.0
    assert recall_at_k(ranked, QRELS, 3) == 0.5
    assert mrr_at_k(ranked, QRELS, 2) == 0.0
    assert mrr_at_k(ranked, QRELS, 3) == pytest.approx(1 / 3)


def test_graded_relevance_and_no_relevant_docs():
    assert ndcg_at_k(["low", "high"], {"high": 2, "low": 1}, 10) < 1.0
    assert ndcg_at_k(["a"], {"a": 0}, 10) == 0.0
    assert recall_at_k(["a"], {}, 10) == 0.0

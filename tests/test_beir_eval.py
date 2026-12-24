import json

import pytest

from rag_assistant.chunking import chunk_documents
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.evaluation import beir
from rag_assistant.evaluation.retrieval import Run, evaluate, markdown_table
from rag_assistant.index import HybridIndex
from rag_assistant.retriever import Retriever


@pytest.fixture
def tiny_beir(tmp_path):
    root = tmp_path / "tiny"
    (root / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Lightning", "text": "Lightning strikes tall trees."},
        {"_id": "d2", "title": "Rain", "text": "Monsoon rain floods low fields."},
        {"_id": "d3", "title": "Wind", "text": "Cyclones bring strong wind."},
    ]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus))
    queries = [
        {"_id": "q1", "text": "lightning trees"},
        {"_id": "q2", "text": "monsoon floods"},
        {"_id": "q3", "text": "unjudged query"},
    ]
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n")
    return root


def test_load_keeps_only_judged_queries(tiny_beir):
    dataset = beir.load(tiny_beir)
    assert dataset.name == "tiny"
    assert len(dataset.corpus) == 3
    assert dataset.queries == {"q1": "lightning trees", "q2": "monsoon floods"}
    assert dataset.qrels == {"q1": {"d1": 1}, "q2": {"d2": 1}}


def test_evaluate_end_to_end(tiny_beir, tmp_path):
    dataset = beir.load(tiny_beir)
    index = HybridIndex(tmp_path / "idx", HashingEmbedder())
    try:
        index.build(chunk_documents(dataset.corpus))
        results = evaluate(Retriever(index), dataset, [Run("bm25"), Run("hybrid")], depth=10)
    finally:
        index.close()
    assert [r["run"] for r in results] == ["bm25", "hybrid"]
    for r in results:
        assert r["ndcg@10"] == pytest.approx(1.0)
        assert r["queries"] == 2
    assert "| bm25 | 1.000 |" in markdown_table(results)


def test_run_parse():
    assert Run.parse("hybrid+rerank") == Run("hybrid", rerank=True)
    assert Run.parse(" dense ").name == "dense"
    with pytest.raises(ValueError):
        Run.parse("dense+magic")

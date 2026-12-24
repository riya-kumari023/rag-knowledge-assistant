from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import Document
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.index import HybridIndex, read_meta


def test_build_writes_metadata(index):
    meta = read_meta(index.root)
    assert meta["documents"] == 4
    assert meta["dense_model"] == "hashing-256"
    assert index.exists()


def test_lexical_search_uses_stemming(index):
    # "measuring" and "fields" only match "measure" and "field" after stemming
    [(chunk, score), *_] = index.lexical_search("measuring fields", k=3)
    assert chunk.doc_id == "sensors"
    assert score > 0


def test_lexical_search_with_only_unknown_words_returns_nothing(index):
    assert index.lexical_search("zzzz qqqq", k=3) == []


def test_dense_search_ranks_the_matching_document_first(index):
    [(chunk, _), *_] = index.dense_search("lentils cumin turmeric garlic", k=2)
    assert chunk.doc_id == "cooking"


def test_index_reloads_from_disk(index, tmp_path):
    root = index.root
    index.close()
    reopened = HybridIndex(root, HashingEmbedder())
    try:
        assert reopened.exists()
        assert reopened.lexical_search("doppler radar", k=1)[0][0].doc_id == "radar"
    finally:
        reopened.close()


def test_rebuild_replaces_old_contents(tmp_path):
    idx = HybridIndex(tmp_path / "i", HashingEmbedder())
    try:
        idx.build(chunk_documents([Document("old", "Old text about volcanoes.")]))
        idx.build(chunk_documents([Document("new", "New text about glaciers.")]))
        assert idx.lexical_search("volcanoes", k=5) == []
        assert idx.dense_search("glaciers", k=5)[0][0].doc_id == "new"
        assert idx.client.count(idx.collection).count == 1
    finally:
        idx.close()

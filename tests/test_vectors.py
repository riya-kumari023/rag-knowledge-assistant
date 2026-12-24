import numpy as np
import pytest

from rag_assistant.documents import Chunk
from rag_assistant.vectors import LocalVectorStore, QdrantVectorStore


def chunk(cid: str, doc: str) -> Chunk:
    return Chunk(cid, doc, f"text of {cid}", title=doc)


def unit(*values: float) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture(params=["local", "qdrant"])
def store(request, tmp_path):
    if request.param == "local":
        s = LocalVectorStore(tmp_path / "vectors")
    else:
        pytest.importorskip("qdrant_client")
        s = QdrantVectorStore(":memory:")
    s.ensure(3)
    yield s
    s.close()


def test_search_ranks_by_cosine_similarity(store):
    store.upsert(
        [chunk("a#0", "a"), chunk("b#0", "b"), chunk("c#0", "c")],
        np.stack([unit(1, 0, 0), unit(1, 1, 0), unit(0, 0, 1)]),
    )
    results = store.search(unit(1, 0.1, 0), k=2)
    assert [c.id for c, _ in results] == ["a#0", "b#0"]
    assert results[0][1] == pytest.approx(float(unit(1, 0.1, 0) @ unit(1, 0, 0)), rel=1e-5)


def test_upsert_replaces_and_delete_removes_whole_documents(store):
    store.upsert([chunk("a#0", "a"), chunk("a#1", "a")], np.stack([unit(1, 0, 0), unit(0, 1, 0)]))
    store.upsert([chunk("a#1", "a"), chunk("b#0", "b")], np.stack([unit(0, 0, 1), unit(1, 1, 1)]))
    assert store.count() == 3
    assert store.search(unit(0, 0, 1), k=1)[0][0].id == "a#1"  # a#1 got its new vector
    store.delete_documents(["a"])
    assert store.count() == 1
    assert [c.id for c in store.iter_chunks()] == ["b#0"]
    assert set(store.get(["a#0", "b#0"])) == {"b#0"}


def test_search_on_an_empty_store_returns_nothing(store):
    assert store.search(unit(1, 0, 0), k=5) == []


def test_local_store_persists_and_reloads(tmp_path):
    store = LocalVectorStore(tmp_path / "v")
    store.ensure(3)
    store.upsert([chunk("a#0", "a")], unit(1, 2, 3)[None, :])
    reopened = LocalVectorStore(tmp_path / "v")
    assert reopened.count() == 1
    assert reopened.search(unit(1, 2, 3), k=1)[0][0] == chunk("a#0", "a")


def test_local_store_refuses_a_model_with_another_dimension(tmp_path):
    store = LocalVectorStore(tmp_path / "v")
    store.ensure(3)
    with pytest.raises(RuntimeError, match="rebuild"):
        LocalVectorStore(tmp_path / "v").ensure(384)

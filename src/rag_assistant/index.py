"""The hybrid index: dense vectors and a BM25 keyword index, built from one chunk set.

Vectors live in an embedded numpy store under the index directory, or in a Qdrant server when a
URL is given. The vector store holds the chunks themselves and is the source of truth: the BM25
index can always be rebuilt from it.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .documents import Chunk
from .embeddings import Embedder
from .lexical import BM25Index
from .vectors import LocalVectorStore, QdrantVectorStore, VectorStore


def read_meta(root: Path) -> dict[str, Any]:
    path = Path(root) / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def write_meta(root: Path, meta: dict[str, Any]) -> None:
    path = Path(root) / "meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(path)


class HybridIndex:
    def __init__(
        self,
        root: Path,
        embedder: Embedder,
        collection: str = "chunks",
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
    ):
        self.root = Path(root)
        self.embedder = embedder
        self.collection = collection
        self.root.mkdir(parents=True, exist_ok=True)
        self.vectors: VectorStore
        if qdrant_url:
            self.vectors = QdrantVectorStore(qdrant_url, collection, api_key=qdrant_api_key)
        else:
            if (self.root / "qdrant").exists() and not (self.root / "vectors").exists():
                raise RuntimeError(
                    f"{self.root} was built by version 0.1 (embedded Qdrant). "
                    "Rebuild it with `rag-assistant ingest`."
                )
            self.vectors = LocalVectorStore(self.root / "vectors" / collection)
        bm25_dir = self.root / "bm25"
        self.bm25 = BM25Index.load(bm25_dir) if (bm25_dir / "ids.json").exists() else None

    def exists(self) -> bool:
        return self.bm25 is not None and self.vectors.exists()

    def ensure_collection(self) -> None:
        """Create the (empty) vector store if it is missing."""
        self.vectors.ensure(self.embedder.dim)

    def count(self) -> int:
        return self.vectors.count()

    def build(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 256,
        progress: Callable[[int, int], None] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Index chunks from scratch, replacing whatever the index held before."""
        if not chunks:
            raise ValueError("there is nothing to index")
        if len({c.id for c in chunks}) != len(chunks):
            raise ValueError("chunk ids must be unique")
        start = time.perf_counter()

        parts = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            parts.append(self.embedder.embed_documents([c.embedding_text() for c in batch]))
            if progress:
                progress(min(i + batch_size, len(chunks)), len(chunks))
        self.vectors.reset(self.embedder.dim)
        self.vectors.upsert(chunks, np.concatenate(parts))
        self.rebuild_lexical(chunks)

        meta = {
            "dense_model": self.embedder.name,
            "dim": self.embedder.dim,
            "collection": self.collection,
            "chunks": len(chunks),
            "documents": len({c.doc_id for c in chunks}),
            "build_seconds": round(time.perf_counter() - start, 1),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(extra_meta or {}),
        }
        write_meta(self.root, meta)
        return meta

    def embed_chunks(self, chunks: Sequence[Chunk], batch_size: int = 256) -> np.ndarray:
        """Embed chunks without touching the index, so callers can do it outside any lock."""
        if not chunks:
            return np.zeros((0, self.embedder.dim), dtype=np.float32)
        return np.concatenate(
            [
                self.embedder.embed_documents(
                    [c.embedding_text() for c in chunks[i : i + batch_size]]
                )
                for i in range(0, len(chunks), batch_size)
            ]
        )

    def upsert_chunks(self, chunks: Sequence[Chunk], vectors: np.ndarray | None = None) -> None:
        """Add or replace chunks in the vector store. The BM25 index is not touched: call
        rebuild_lexical() once a batch of changes is complete."""
        self.ensure_collection()
        self.vectors.upsert(chunks, self.embed_chunks(chunks) if vectors is None else vectors)

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        """Remove every chunk of the given documents from the vector store."""
        self.vectors.delete_documents(doc_ids)

    def iter_chunks(self) -> Iterator[Chunk]:
        return self.vectors.iter_chunks()

    def rebuild_lexical(self, chunks: Sequence[Chunk] | None = None) -> None:
        """Rebuild the BM25 index from the vector store (or from the chunks given).

        BM25 statistics (document frequencies, average length) depend on the whole corpus, so
        the index is rebuilt rather than patched; for tens of thousands of chunks this takes
        about a second."""
        if chunks is None:
            chunks = list(self.iter_chunks())
        bm25_dir = self.root / "bm25"
        if not chunks:
            self.bm25 = None
            shutil.rmtree(bm25_dir, ignore_errors=True)
            return
        bm25 = BM25Index()
        bm25.build([c.id for c in chunks], [c.embedding_text() for c in chunks])
        tmp_dir = self.root / "bm25.tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        bm25.save(tmp_dir)
        shutil.rmtree(bm25_dir, ignore_errors=True)
        tmp_dir.replace(bm25_dir)
        self.bm25 = bm25

    def dense_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self.vectors.count() == 0:
            return []
        return self.vectors.search(self.embedder.embed_query(query), k)

    def lexical_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            return []
        scored = self.bm25.search(query, k)
        chunks = self.get_chunks([chunk_id for chunk_id, _ in scored])
        return [(chunks[cid], score) for cid, score in scored if cid in chunks]

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        return self.vectors.get(chunk_ids)

    def close(self) -> None:
        self.vectors.close()

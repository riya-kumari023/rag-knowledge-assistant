"""The hybrid index: dense vectors in Qdrant and a BM25 keyword index, built from one chunk set."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from .documents import Chunk
from .embeddings import Embedder
from .lexical import BM25Index

_ID_NAMESPACE = uuid.UUID("6f1c2a52-9a4e-4c71-9b39-2f8f4b1a7c10")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs, so each chunk id maps to a stable UUID."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def read_meta(root: Path) -> dict[str, Any]:
    path = Path(root) / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


class HybridIndex:
    def __init__(
        self,
        root: Path,
        embedder: Embedder,
        collection: str = "chunks",
        qdrant_url: str | None = None,
    ):
        self.root = Path(root)
        self.embedder = embedder
        self.collection = collection
        self.root.mkdir(parents=True, exist_ok=True)
        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url)
        else:
            self.client = QdrantClient(path=str(self.root / "qdrant"))
        bm25_dir = self.root / "bm25"
        self.bm25 = BM25Index.load(bm25_dir) if (bm25_dir / "ids.json").exists() else None

    def exists(self) -> bool:
        return self.bm25 is not None and self.client.collection_exists(self.collection)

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

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=self.embedder.dim, distance=models.Distance.COSINE
            ),
        )
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors = self.embedder.embed_documents([c.embedding_text() for c in batch])
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=point_id(c.id), vector=v.tolist(), payload=asdict(c))
                    for c, v in zip(batch, vectors, strict=True)
                ],
            )
            if progress:
                progress(min(i + batch_size, len(chunks)), len(chunks))

        self.bm25 = BM25Index()
        self.bm25.build([c.id for c in chunks], [c.embedding_text() for c in chunks])
        self.bm25.save(self.root / "bm25")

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
        (self.root / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def dense_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        vector = self.embedder.embed_query(query)
        response = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=True
        )
        return [(Chunk(**p.payload), float(p.score)) for p in response.points]

    def lexical_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            return []
        scored = self.bm25.search(query, k)
        chunks = self.get_chunks([chunk_id for chunk_id, _ in scored])
        return [(chunks[cid], score) for cid, score in scored if cid in chunks]

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        records = self.client.retrieve(
            self.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True
        )
        return {r.payload["id"]: Chunk(**r.payload) for r in records}

    def close(self) -> None:
        self.client.close()

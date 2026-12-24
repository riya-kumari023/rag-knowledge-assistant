"""Vector stores for chunk embeddings: an embedded numpy store, or a Qdrant server.

The embedded store keeps every vector in one matrix and searches it exactly (one matrix-vector
product). For tens of thousands of chunks that takes about a millisecond and a few tens of MB,
which is what lets the service run in 512 MB of memory. A Qdrant server (QDRANT_URL) suits
corpora too large to keep in the app's memory, or several app instances sharing one index.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .documents import Chunk


class VectorStore(Protocol):
    def ensure(self, dim: int) -> None:
        """Create the (empty) store for vectors of dim dimensions, if it is missing."""

    def exists(self) -> bool: ...

    def count(self) -> int: ...

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Add chunks, replacing any with the same id."""

    def delete_documents(self, doc_ids: Sequence[str]) -> None: ...

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """The k chunks most similar to vector, by cosine similarity, best first."""

    def get(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]: ...

    def iter_chunks(self) -> Iterator[Chunk]: ...

    def reset(self, dim: int) -> None:
        """Remove everything and start an empty store."""

    def close(self) -> None: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class LocalVectorStore:
    """Vectors in a .npy matrix and chunks in a JSON Lines file, row for row.

    Every change rewrites both files (to temporary names, then renamed into place), so the store
    on disk is always complete. Callers sharing one store across threads must lock around it."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._vectors_path = self.directory / "vectors.npy"
        self._chunks_path = self.directory / "chunks.jsonl"
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._chunks: list[Chunk] = []
        self._rows: dict[str, int] = {}
        if self.exists():
            self._vectors = np.load(self._vectors_path)
            with self._chunks_path.open(encoding="utf-8") as f:
                self._chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
            if len(self._chunks) != len(self._vectors):
                raise RuntimeError(f"{self.directory} is inconsistent: rebuild the index")
            self._reindex()

    def _reindex(self) -> None:
        self._rows = {chunk.id: row for row, chunk in enumerate(self._chunks)}

    def _save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp_vectors = self.directory / "vectors.tmp.npy"
        tmp_chunks = self.directory / "chunks.tmp.jsonl"
        np.save(tmp_vectors, self._vectors)
        with tmp_chunks.open("w", encoding="utf-8") as f:
            for chunk in self._chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        os.replace(tmp_vectors, self._vectors_path)
        os.replace(tmp_chunks, self._chunks_path)

    def exists(self) -> bool:
        return self._vectors_path.exists() and self._chunks_path.exists()

    def ensure(self, dim: int) -> None:
        if self.exists():
            if self._vectors.shape[1] != dim:
                raise RuntimeError(
                    f"the index holds {self._vectors.shape[1]}-dimensional vectors but the "
                    f"embedding model makes {dim}-dimensional ones: rebuild the index"
                )
            return
        self.reset(dim)

    def reset(self, dim: int) -> None:
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks = []
        self._rows = {}
        self._save()

    def count(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("need one vector per chunk")
        if not chunks:
            return
        vectors = _normalise(vectors)
        new_ids = {c.id for c in chunks}
        keep = [row for row, chunk in enumerate(self._chunks) if chunk.id not in new_ids]
        self._chunks = [self._chunks[row] for row in keep] + list(chunks)
        self._vectors = np.concatenate([self._vectors[keep], vectors]).astype(np.float32)
        self._reindex()
        self._save()

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        drop = set(doc_ids)
        keep = [row for row, chunk in enumerate(self._chunks) if chunk.doc_id not in drop]
        if len(keep) == len(self._chunks):
            return
        self._chunks = [self._chunks[row] for row in keep]
        self._vectors = self._vectors[keep]
        self._reindex()
        self._save()

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self._chunks or k < 1:
            return []
        scores = self._vectors @ _normalise(vector)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self._chunks[row], float(scores[row])) for row in top]

    def get(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        return {cid: self._chunks[self._rows[cid]] for cid in chunk_ids if cid in self._rows}

    def iter_chunks(self) -> Iterator[Chunk]:
        yield from list(self._chunks)

    def close(self) -> None:
        pass


_ID_NAMESPACE = uuid.UUID("6f1c2a52-9a4e-4c71-9b39-2f8f4b1a7c10")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs, so each chunk id maps to a stable UUID."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


class QdrantVectorStore:
    """Chunks in a Qdrant collection. Needs the `qdrant` extra: pip install '.[qdrant]'.

    `location` is a server URL, or ":memory:" for an in-process Qdrant (used by the tests)."""

    def __init__(
        self,
        location: str,
        collection: str = "chunks",
        api_key: str | None = None,
        batch_size: int = 256,
    ):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise RuntimeError(
                "QDRANT_URL is set but qdrant-client is not installed: "
                "pip install 'rag-knowledge-assistant[qdrant]'"
            ) from exc
        self._models = models
        self.collection = collection
        self.batch_size = batch_size
        if location == ":memory:":
            self.client = QdrantClient(location=":memory:")
            self.remote = False
        else:
            self.client = QdrantClient(url=location, api_key=api_key)
            self.remote = True

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure(self, dim: int) -> None:
        if self.exists():
            return
        models = self._models
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        if self.remote:
            # Lets the server delete one document's chunks without scanning them all.
            self.client.create_payload_index(
                self.collection, "doc_id", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def reset(self, dim: int) -> None:
        if self.exists():
            self.client.delete_collection(self.collection)
        self.ensure(dim)

    def count(self) -> int:
        if not self.exists():
            return 0
        return self.client.count(self.collection, exact=True).count

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("need one vector per chunk")
        models = self._models
        for i in range(0, len(chunks), self.batch_size):
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=point_id(c.id), vector=v.tolist(), payload=asdict(c))
                    for c, v in zip(
                        chunks[i : i + self.batch_size],
                        vectors[i : i + self.batch_size],
                        strict=True,
                    )
                ],
            )

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        if not doc_ids or not self.exists():
            return
        models = self._models
        condition = models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[condition])),
        )

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.exists():
            return []
        response = self.client.query_points(
            self.collection, query=np.asarray(vector).tolist(), limit=k, with_payload=True
        )
        return [(Chunk(**p.payload), float(p.score)) for p in response.points]

    def get(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        if not chunk_ids or not self.exists():
            return {}
        records = self.client.retrieve(
            self.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True
        )
        return {r.payload["id"]: Chunk(**r.payload) for r in records}

    def iter_chunks(self) -> Iterator[Chunk]:
        if not self.exists():
            return
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection, limit=1024, offset=offset, with_payload=True, with_vectors=False
            )
            for record in records:
                yield Chunk(**record.payload)
            if offset is None:
                return

    def close(self) -> None:
        self.client.close()

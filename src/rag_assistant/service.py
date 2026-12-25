"""The knowledge base behind the web service: one index, searched and changed safely from many
request threads, plus the answerer that turns search results into cited answers."""

from __future__ import annotations

import logging
import re
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import llm as llm_module
from .answer import Answerer
from .cache import AnswerCache, normalise_question
from .chunking import chunk_documents
from .config import Settings
from .documents import SUPPORTED_SUFFIXES, Document, load_file
from .embeddings import Embedder
from .index import HybridIndex, read_meta, write_meta
from .rerank import Reranker
from .retriever import Hit, Retriever

log = logging.getLogger(__name__)

UPLOAD_PREFIX = "uploads/"
_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]+")
_FROM_SETTINGS: Any = object()


class DocumentError(ValueError):
    """A file that cannot be indexed (wrong type, no text, unreadable)."""


def safe_filename(name: str) -> str:
    """A file name with no directories or unusual characters, safe to use in a document id."""
    base = Path(name.replace("\\", "/")).name
    base = _UNSAFE.sub("_", base).strip(" .")
    stem, dot, suffix = base.rpartition(".")
    if not dot:
        stem, suffix = base, ""
    stem = stem[:120] or "document"
    return f"{stem}.{suffix.lower()}" if suffix else stem


class KnowledgeBase:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        llm: llm_module.ChatModel | None = _FROM_SETTINGS,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        meta = read_meta(settings.index_dir)
        if embedder is None:
            from .embeddings import FastEmbedEmbedder

            # An existing index must be queried with the model that built it.
            model = meta.get("dense_model") or settings.dense_model
            embedder = FastEmbedEmbedder(
                model, settings.model_cache_dir, threads=settings.embed_threads
            )
        self.embedder = embedder
        self.index = HybridIndex(
            settings.index_dir,
            embedder,
            collection=meta.get("collection", "chunks"),
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
        )
        # Reads and writes of the index take this lock; embedding happens outside it.
        self._lock = threading.RLock()
        # Only one change (upload or delete) runs at a time.
        self._write_lock = threading.Lock()
        self._reranker = reranker
        # Changes with every upload or delete, so cached answers from older documents expire.
        self.version = 0
        self.cache = AnswerCache(settings.answer_cache_size, settings.answer_cache_ttl)

        self.index.ensure_collection()
        chunks = list(self.index.iter_chunks())
        if self.index.bm25 is None and chunks:
            # The BM25 files live next to the app; Qdrant (embedded or a server) holds the
            # chunks, so the keyword index can always be rebuilt from it.
            log.info("rebuilding the BM25 index from %d chunks", len(chunks))
            self.index.rebuild_lexical(chunks)
        self._documents = self._summarise(chunks)

        self.llm = llm_module.from_settings(settings) if llm is _FROM_SETTINGS else llm
        self.retriever = Retriever(self.index, reranker)
        self.answerer = Answerer(self.search, self.llm, passages=settings.answer_passages)
        log.info(
            "knowledge base ready: %d documents, %d chunks, model %s, answers by %s",
            len(self._documents),
            len(chunks),
            embedder.name,
            self.llm.name if self.llm else "extraction (no LLM configured)",
        )

    # ---- reading -------------------------------------------------------------------------

    @staticmethod
    def _summarise(chunks: Sequence) -> dict[str, dict[str, Any]]:
        documents: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            doc = documents.setdefault(
                chunk.doc_id,
                {"doc_id": chunk.doc_id, "title": chunk.title, "source": chunk.source, "chunks": 0},
            )
            doc["chunks"] += 1
        return documents

    @property
    def ready(self) -> bool:
        return bool(self._documents)

    def _get_reranker(self) -> Reranker:
        with self._lock:
            if self._reranker is None:
                from .rerank import CrossEncoderReranker

                self._reranker = CrossEncoderReranker(
                    self.settings.rerank_model,
                    self.settings.model_cache_dir,
                    threads=self.settings.embed_threads,
                )
                self.retriever.reranker = self._reranker
            return self._reranker

    def search(
        self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = False
    ) -> list[Hit]:
        if rerank:
            self._get_reranker()
        with self._lock:
            return self.retriever.search(query, k=k, mode=mode, rerank=rerank)

    def ask(
        self, question: str, k: int | None = None, mode: str = "hybrid", rerank: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Answer events as Answerer.stream yields them, from the cache when the same question
        was answered recently. The "done" event says whether it came from the cache."""
        k = k or self.answerer.passages
        key = (normalise_question(question), k, mode, rerank, self.version)
        start = time.perf_counter()
        cached = self.cache.get(key)
        if cached is not None:
            cached.update(
                question=question,
                cached=True,
                timings_ms={"total": round((time.perf_counter() - start) * 1000, 1)},
            )
            yield {
                "type": "sources",
                "method": cached["method"],
                "model": cached["model"],
                "sources": cached["sources"],
            }
            yield {"type": "token", "text": cached["answer"]}
            yield cached
            return
        for event in self.answerer.stream(question, k=k, mode=mode, rerank=rerank):
            if event["type"] == "done":
                event = {**event, "cached": False}
                # Only complete model answers: an extractive fallback (the model was down or
                # out of quota) or a cut-off answer should be retried, not remembered.
                if event["method"] == "llm" and not event["warnings"]:
                    self.cache.put(key, event)
            yield event

    def answer(
        self, question: str, k: int | None = None, mode: str = "hybrid", rerank: bool = False
    ) -> dict[str, Any]:
        """The final answer of ask() (its "done" event, minus the type)."""
        final: dict[str, Any] = {}
        for event in self.ask(question, k=k, mode=mode, rerank=rerank):
            if event["type"] == "done":
                final = {key: value for key, value in event.items() if key != "type"}
        return final

    def stats(self) -> dict[str, Any]:
        with self._lock:
            documents = len(self._documents)
            chunks = sum(d["chunks"] for d in self._documents.values())
        return {"documents": documents, "chunks": chunks, "dense_model": self.embedder.name}

    def list_documents(
        self, offset: int = 0, limit: int = 50, query: str | None = None
    ) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            docs = sorted(self._documents.values(), key=lambda d: (d["title"].lower(), d["doc_id"]))
        if query:
            needle = query.lower()
            docs = [
                d for d in docs if needle in d["title"].lower() or needle in d["doc_id"].lower()
            ]
        return len(docs), [dict(d) for d in docs[offset : offset + limit]]

    # ---- changing ------------------------------------------------------------------------

    def parse_upload(self, filename: str, data: bytes) -> Document:
        """Turn an uploaded file into a Document with id uploads/<name>."""
        name = safe_filename(filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise DocumentError(f"{name}: only .txt, .md and .pdf files can be indexed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / UPLOAD_PREFIX / name
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            try:
                doc = load_file(path, root)
            except Exception as exc:  # pypdf raises many kinds of errors on broken files
                raise DocumentError(f"{name}: could not read the file ({exc})") from exc
        if doc is None:
            raise DocumentError(f"{name}: no text found (a scanned PDF needs OCR first)")
        return doc

    def add_documents(self, docs: Sequence[Document]) -> list[dict[str, Any]]:
        """Index documents, replacing any already indexed under the same ids."""
        if not docs:
            return []
        chunks = chunk_documents(docs, self.settings.chunk_words, self.settings.overlap_words)
        with self._write_lock:
            vectors = self.index.embed_chunks(chunks)  # slow part, outside the read lock
            with self._lock:
                self.index.delete_documents([d.id for d in docs])
                self.index.upsert_chunks(chunks, vectors)
                self.index.rebuild_lexical()
                for doc in docs:
                    self._documents.pop(doc.id, None)
                self._documents.update(self._summarise(chunks))
                self._write_meta()
                self._changed()
        added = self._summarise(chunks)
        return [added[d.id] for d in docs if d.id in added]

    def delete_document(self, doc_id: str) -> bool:
        with self._write_lock, self._lock:
            if doc_id not in self._documents:
                return False
            self.index.delete_documents([doc_id])
            self.index.rebuild_lexical()
            del self._documents[doc_id]
            self._write_meta()
            self._changed()
            return True

    def _changed(self) -> None:
        self.version += 1
        self.cache.clear()

    def _write_meta(self) -> None:
        meta = read_meta(self.settings.index_dir)
        meta.update(
            {
                "dense_model": self.embedder.name,
                "dim": self.embedder.dim,
                "collection": self.index.collection,
                "documents": len(self._documents),
                "chunks": sum(d["chunks"] for d in self._documents.values()),
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        write_meta(self.settings.index_dir, meta)

    def close(self) -> None:
        with self._lock:
            self.index.close()
            if self.llm is not None and hasattr(self.llm, "close"):
                self.llm.close()

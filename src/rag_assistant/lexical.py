"""BM25 keyword index (bm25s), with English stop words removed and Snowball stemming."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import bm25s
from py_rust_stemmers import SnowballStemmer


class BM25Index:
    """Keyword search over chunk texts. k1 and b default to Lucene's and Elasticsearch's values."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._stemmer = SnowballStemmer("english")
        self._tokenizer = bm25s.tokenization.Tokenizer(
            stopwords="en", stemmer=self._stemmer.stem_word
        )
        self._model: bm25s.BM25 | None = None
        self.ids: list[str] = []

    def build(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        self._tokenizer.reset_vocab()
        tokens = self._tokenizer.tokenize(
            list(texts), update_vocab=True, return_as="ids", show_progress=False
        )
        self._model = bm25s.BM25(k1=self.k1, b=self.b)
        self._model.index(tokens, show_progress=False)
        self.ids = list(ids)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return up to k (id, score) pairs. Words the index has never seen are ignored, so a
        query made only of unknown words returns nothing."""
        if self._model is None or not self.ids or k < 1:
            return []
        tokens = self._tokenizer.tokenize(
            [query], update_vocab=False, return_as="ids", show_progress=False
        )
        docs, scores = self._model.retrieve(tokens, k=min(k, len(self.ids)), show_progress=False)
        return [
            (self.ids[int(i)], float(s)) for i, s in zip(docs[0], scores[0], strict=True) if s > 0
        ]

    def save(self, directory: Path) -> None:
        if self._model is None:
            raise RuntimeError("build the index before saving it")
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(str(directory), show_progress=False)
        self._tokenizer.save_vocab(str(directory))
        self._tokenizer.save_stopwords(str(directory))
        (directory / "ids.json").write_text(json.dumps(self.ids))
        (directory / "params.json").write_text(json.dumps({"k1": self.k1, "b": self.b}))

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        index = cls(**json.loads((directory / "params.json").read_text()))
        index._model = bm25s.BM25.load(str(directory), show_progress=False)
        index._tokenizer.load_vocab(str(directory))
        index._tokenizer.load_stopwords(str(directory))
        index.ids = json.loads((directory / "ids.json").read_text())
        return index

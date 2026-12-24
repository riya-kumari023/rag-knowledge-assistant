"""Split documents into overlapping chunks along sentence boundaries."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .documents import Chunk, Document

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, never across a paragraph break. Whitespace is normalised."""
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = " ".join(paragraph.split())
        if paragraph:
            sentences.extend(s for s in _SENTENCE_END.split(paragraph) if s)
    return sentences


def chunk_document(doc: Document, max_words: int = 250, overlap_words: int = 50) -> list[Chunk]:
    """Pack whole sentences into chunks of at most max_words words.

    Each chunk starts with the last sentences of the one before it (up to overlap_words words),
    so a fact that straddles a boundary still appears whole in one chunk. A sentence longer
    than max_words is cut into pieces of max_words words.
    """
    if max_words < 1 or not 0 <= overlap_words < max_words:
        raise ValueError("need max_words >= 1 and 0 <= overlap_words < max_words")

    pieces: list[list[str]] = []
    for sentence in split_sentences(doc.text):
        words = sentence.split()
        pieces.extend(words[i : i + max_words] for i in range(0, len(words), max_words))

    groups: list[list[list[str]]] = []
    current: list[list[str]] = []
    count = 0
    for piece in pieces:
        if current and count + len(piece) > max_words:
            groups.append(current)
            carry: list[list[str]] = []
            carried = 0
            for previous in reversed(current):
                if carried + len(previous) > overlap_words:
                    break
                carry.insert(0, previous)
                carried += len(previous)
            if carried + len(piece) > max_words:
                carry, carried = [], 0
            current, count = carry, carried
        current.append(piece)
        count += len(piece)
    if current:
        groups.append(current)

    return [
        Chunk(
            id=f"{doc.id}#{position}",
            doc_id=doc.id,
            text=" ".join(" ".join(piece) for piece in group),
            title=doc.title,
            position=position,
            source=doc.source,
        )
        for position, group in enumerate(groups)
    ]


def chunk_documents(
    docs: Iterable[Document], max_words: int = 250, overlap_words: int = 50
) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, max_words, overlap_words)]

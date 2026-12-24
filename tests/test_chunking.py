import pytest

from rag_assistant.chunking import chunk_document, split_sentences
from rag_assistant.documents import Document


def sentences(n: int, words: int = 10) -> str:
    return " ".join(f"S{i} " + " ".join(["word"] * (words - 2)) + " end." for i in range(n))


def test_split_sentences_keeps_paragraphs_apart_and_normalises_whitespace():
    text = "First one.  Second\n one!\n\nNew   paragraph? Yes"
    assert split_sentences(text) == ["First one.", "Second one!", "New paragraph?", "Yes"]


def test_short_document_is_one_chunk():
    doc = Document("d", "Just a short note.", title="Note")
    [chunk] = chunk_document(doc, max_words=50, overlap_words=10)
    assert chunk.id == "d#0"
    assert chunk.text == "Just a short note."
    assert chunk.embedding_text() == "Note\nJust a short note."


def test_chunks_respect_the_word_limit_and_overlap():
    doc = Document("d", sentences(20))  # 20 sentences of 10 words
    chunks = chunk_document(doc, max_words=50, overlap_words=20)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    for previous, current in zip(chunks, chunks[1:], strict=False):
        # the last two sentences (20 words) of one chunk open the next
        assert current.text.startswith(" ".join(previous.text.split()[-20:]))
    # every sentence appears somewhere
    joined = " ".join(c.text for c in chunks)
    assert all(f"S{i} " in joined for i in range(20))


def test_overlong_sentence_is_split():
    doc = Document("d", " ".join(["word"] * 120) + ".")
    chunks = chunk_document(doc, max_words=50, overlap_words=0)
    assert [len(c.text.split()) for c in chunks] == [50, 50, 20]


def test_no_overlap_means_no_repeated_text():
    doc = Document("d", sentences(10))
    chunks = chunk_document(doc, max_words=30, overlap_words=0)
    assert sum(len(c.text.split()) for c in chunks) == 100


@pytest.mark.parametrize("max_words,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_sizes_are_rejected(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_document(Document("d", "text."), max_words, overlap)

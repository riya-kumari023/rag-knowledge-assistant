import pytest

from rag_assistant.answer import (
    NOT_FOUND,
    Answerer,
    Source,
    build_messages,
    extractive_answer,
    parse_citations,
)
from rag_assistant.documents import Chunk
from rag_assistant.llm import LLMError
from rag_assistant.retriever import Hit

CHUNKS = [
    Chunk("a#0", "a", "Lightning forms when charge separates in clouds. It heats air.", "Storms"),
    Chunk(
        "b#0", "b", "Field mills measure the electric field near the ground.", "Sensors", 0, "b.md"
    ),
]


def search_returning(chunks):
    def search(query, k, mode, rerank):
        return [Hit(c, 1.0 / (i + 1)) for i, c in enumerate(chunks[:k])]

    return search


class FakeLLM:
    name = "fake-model"

    def __init__(self, pieces=None, error_after=None):
        self.pieces = pieces or ["Lightning comes from ", "charge separation [1]."]
        self.error_after = error_after
        self.messages = None

    def stream(self, messages):
        self.messages = messages
        for i, piece in enumerate(self.pieces):
            if self.error_after is not None and i == self.error_after:
                raise LLMError("boom")
            yield piece
        if self.error_after is not None and self.error_after >= len(self.pieces):
            raise LLMError("boom")


def test_messages_number_the_passages_and_include_the_question():
    sources = [Source(n, c, 1.0) for n, c in enumerate(CHUNKS, start=1)]
    system, user = build_messages("What makes lightning?", sources)
    assert system["role"] == "system" and "square brackets" in system["content"]
    assert "[1] Storms\nLightning forms" in user["content"]
    assert "[2] Sensors (b.md)\nField mills" in user["content"]
    assert user["content"].endswith("Question: What makes lightning?")


@pytest.mark.parametrize(
    "text,valid,invalid",
    [
        ("A [1]. B [2][3].", [1, 2, 3], []),
        ("A [1, 2]. B [2; 3]. C [1].", [1, 2, 3], []),
        ("A [4]. B [0]. C [2].", [2], [4, 0]),
        ("No citations: a list [x] and a year [2019] are not passage numbers.", [], []),
    ],
)
def test_parse_citations(text, valid, invalid):
    assert parse_citations(text, 3) == (valid, invalid)


def test_extractive_answer_picks_matching_sentences_with_citations():
    sources = [Source(n, c, 1.0) for n, c in enumerate(CHUNKS, start=1)]
    text, cited = extractive_answer("how do field mills measure the electric field?", sources)
    assert text == "Field mills measure the electric field near the ground [2]."
    assert cited == [2]


def test_extractive_answer_with_no_shared_terms_is_empty():
    sources = [Source(1, CHUNKS[0], 1.0)]
    assert extractive_answer("zebra quantum pancakes", sources) == ("", [])


def test_stream_with_an_llm_emits_sources_tokens_then_a_grounded_answer():
    llm = FakeLLM()
    events = list(Answerer(search_returning(CHUNKS), llm).stream("What makes lightning?"))
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert events[0]["method"] == "llm" and len(events[0]["sources"]) == 2
    done = events[-1]
    assert done["answer"] == "Lightning comes from charge separation [1]."
    assert done["citations"] == [1]
    assert done["grounded"] is True
    assert done["warnings"] == []
    assert [s["cited"] for s in done["sources"]] == [True, False]
    assert {"retrieval", "first_token", "generation", "total"} <= set(done["timings_ms"])


def test_answer_without_citations_is_flagged():
    answer = Answerer(search_returning(CHUNKS), FakeLLM(["Lightning is hot."])).answer("q")
    assert answer["grounded"] is False
    assert any("cites no passage" in w for w in answer["warnings"])


def test_answer_citing_missing_passages_warns():
    answer = Answerer(search_returning(CHUNKS), FakeLLM(["Yes [1][7]."])).answer("q")
    assert answer["citations"] == [1]
    assert any("[7]" in w for w in answer["warnings"])


def test_llm_failure_before_any_text_falls_back_to_extraction():
    llm = FakeLLM(error_after=0)
    answer = Answerer(search_returning(CHUNKS), llm).answer("how do field mills measure fields")
    assert answer["method"] == "extractive"
    assert answer["citations"] == [2]
    assert answer["warnings"] == [
        "The language model is unavailable (it returned an error), so this answer is extracted "
        "from the passages."
    ]


def test_llm_failure_mid_answer_keeps_the_text_and_warns():
    llm = FakeLLM(["Partial answer [1]", " and more"], error_after=1)
    answer = Answerer(search_returning(CHUNKS), llm).answer("q")
    assert answer["method"] == "llm"
    assert answer["answer"] == "Partial answer [1]"
    assert any("cut off" in w for w in answer["warnings"])


def test_without_an_llm_the_answer_is_extracted():
    answer = Answerer(search_returning(CHUNKS), None).answer("what heats air in lightning")
    assert answer["method"] == "extractive"
    assert answer["model"] is None
    assert "It heats air [1]." in answer["answer"]


def test_no_results_skips_the_llm():
    llm = FakeLLM()
    answer = Answerer(search_returning([]), llm).answer("anything")
    assert answer["method"] == "none"
    assert answer["answer"] == NOT_FOUND
    assert llm.messages is None


def test_reasoning_tags_are_not_shown():
    llm = FakeLLM(["<think>let me see</think>", "\n\nCharge separates [1]."])
    answer = Answerer(search_returning(CHUNKS), llm).answer("q")
    assert answer["answer"] == "Charge separates [1]."

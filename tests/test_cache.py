import pytest

from rag_assistant.cache import AnswerCache, normalise_question


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize(
    "question",
    ["What forms lightning?", "what forms   lightning", " WHAT FORMS LIGHTNING ?! "],
)
def test_trivially_different_questions_share_a_key(question):
    assert normalise_question(question) == "what forms lightning"


def test_answers_expire_after_the_ttl():
    clock = Clock()
    cache = AnswerCache(size=10, ttl=60, clock=clock)
    cache.put("q", {"answer": "a"})
    clock.now = 60
    assert cache.get("q") == {"answer": "a"}
    clock.now = 61
    assert cache.get("q") is None
    assert len(cache) == 0


def test_the_least_recently_used_answer_is_dropped_first():
    cache = AnswerCache(size=2, ttl=60)
    cache.put("a", {"n": 1})
    cache.put("b", {"n": 2})
    cache.get("a")
    cache.put("c", {"n": 3})
    assert cache.get("b") is None
    assert cache.get("a") == {"n": 1} and cache.get("c") == {"n": 3}


def test_callers_get_copies_they_can_change():
    cache = AnswerCache(size=2, ttl=60)
    value = {"sources": [{"n": 1}]}
    cache.put("q", value)
    value["sources"].append({"n": 2})
    got = cache.get("q")
    got["sources"].clear()
    assert cache.get("q") == {"sources": [{"n": 1}]}


@pytest.mark.parametrize("size, ttl", [(0, 60), (10, 0)])
def test_a_zero_size_or_ttl_turns_the_cache_off(size, ttl):
    cache = AnswerCache(size=size, ttl=ttl)
    cache.put("q", {"answer": "a"})
    assert not cache.enabled and cache.get("q") is None

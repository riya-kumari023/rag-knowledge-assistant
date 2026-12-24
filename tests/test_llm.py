import json

import httpx
import pytest

from rag_assistant.llm import LLMError, OpenAICompatibleLLM, iter_sse_deltas, strip_thinking


def sse_body(*pieces: str, done: bool = True) -> bytes:
    events = [
        "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) for piece in pieces
    ]
    if done:
        events.append("data: [DONE]")
    return ("\n\n".join(events) + "\n\n").encode()


def make_llm(handler, **kwargs) -> tuple[OpenAICompatibleLLM, list[float]]:
    sleeps: list[float] = []
    llm = OpenAICompatibleLLM(
        "http://llm.test/v1",
        "test-model",
        api_key="secret",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        **kwargs,
    )
    return llm, sleeps


def test_streams_content_and_sends_an_openai_style_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse_body("Hello", ", world"))

    llm, _ = make_llm(handler, extra={"reasoning_effort": "low"})
    assert list(llm.stream([{"role": "user", "content": "hi"}])) == ["Hello", ", world"]
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["stream"] is True
    assert seen["body"]["reasoning_effort"] == "low"


def test_sse_parser_skips_comments_reasoning_and_empty_deltas():
    lines = [
        ": keep-alive",
        "",
        'data: {"choices": [{"delta": {"role": "assistant"}}]}',
        'data: {"choices": [{"delta": {"reasoning": "hmm", "content": null}}]}',
        'data: {"choices": [{"delta": {"content": "Answer"}}]}',
        "data: [DONE]",
        'data: {"choices": [{"delta": {"content": "after done"}}]}',
    ]
    assert list(iter_sse_deltas(lines)) == ["Answer"]


def test_error_event_mid_stream_raises():
    with pytest.raises(LLMError, match="overloaded"):
        list(iter_sse_deltas(['data: {"error": {"message": "overloaded"}}']))


def test_retries_server_errors_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, content=sse_body("ok"))

    llm, sleeps = make_llm(handler)
    assert list(llm.stream([])) == ["ok"]
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_rate_limit_with_a_long_retry_after_fails_fast():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "3600"}, json={"error": "quota"})

    llm, sleeps = make_llm(handler)
    with pytest.raises(LLMError, match="rate limiting") as info:
        list(llm.stream([]))
    assert info.value.status == 429
    assert info.value.reason == "its usage limit has been reached for now"
    assert sleeps == []


def test_bad_api_key_is_not_retried_and_says_so():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    llm, _ = make_llm(handler)
    with pytest.raises(LLMError, match="API key"):
        list(llm.stream([]))
    assert len(calls) == 1


def test_unreachable_server_raises_after_retries():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    llm, sleeps = make_llm(handler)
    with pytest.raises(LLMError, match="could not reach") as info:
        list(llm.stream([]))
    assert len(sleeps) == 2
    assert "llm.test" not in info.value.reason


@pytest.mark.parametrize(
    "pieces",
    [
        ["<think>plan it</think>The answer [1]."],
        ["<thi", "nk>plan", " it</th", "ink>The answer [1]."],
        ["The answer [1]."],
    ],
)
def test_strip_thinking_removes_reasoning_even_when_tags_are_split(pieces):
    assert "".join(strip_thinking(pieces)) == "The answer [1]."


def test_strip_thinking_keeps_text_that_only_looks_like_a_tag_start():
    assert "".join(strip_thinking(["a < b and c <", "d"])) == "a < b and c <d"

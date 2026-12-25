import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from rag_assistant.config import Settings
from rag_assistant.llm import (
    LLMError,
    OpenAICompatibleLLM,
    from_settings,
    iter_sse_deltas,
    strip_reasoning,
    strip_thinking,
)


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


def test_a_request_that_cannot_be_built_is_not_retried_and_hides_the_key():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.LocalProtocolError("Illegal header value b'Bearer secret\\n'")

    llm, sleeps = make_llm(handler)
    with pytest.raises(LLMError) as info:
        list(llm.stream([]))
    assert len(calls) == 1 and sleeps == []
    assert info.value.reason == "its settings are invalid"
    assert "RAG_LLM_API_KEY" in str(info.value)
    assert "secret" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_a_key_ending_in_a_newline_fails_once_on_a_real_connection():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sleeps: list[float] = []
    llm = OpenAICompatibleLLM(
        f"http://127.0.0.1:{server.server_address[1]}/v1",
        "test-model",
        api_key="secret\n",
        sleep=sleeps.append,
    )
    try:
        with pytest.raises(LLMError) as info:
            list(llm.stream([]))
    finally:
        llm.close()
        server.shutdown()
        server.server_close()
    assert info.value.reason == "its settings are invalid"
    assert sleeps == []


def test_whitespace_around_settings_is_dropped(monkeypatch):
    monkeypatch.setenv("RAG_LLM_API_KEY", "  secret\n")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-model \r\n")
    monkeypatch.setenv("RAG_ADMIN_TOKEN", " \n")
    settings = Settings()
    assert settings.llm_api_key == "secret"
    assert settings.llm_model == "test-model"
    assert settings.admin_token is None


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


@pytest.mark.parametrize(
    "pieces",
    [
        ["<thought>*   Question: plan it</thought>The answer [1]."],
        ["<thou", "ght>plan", " it</tho", "ught>The answer [1]."],
        ["<think>plan</think><thought>more</thought>The answer [1]."],
        ["The answer [1]."],
    ],
)
def test_strip_reasoning_removes_gemma_thoughts_and_think_sections(pieces):
    assert "".join(strip_reasoning(pieces)) == "The answer [1]."


def test_retries_come_from_settings(monkeypatch):
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-model")
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "4")
    llm = from_settings(Settings())
    assert llm is not None and llm.max_retries == 4
    llm.close()


def test_retries_setting_is_validated(monkeypatch):
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "-1")
    with pytest.raises(ValueError, match="RAG_LLM_MAX_RETRIES"):
        Settings().validate()


def gemini_quota_error(delay: str) -> httpx.Response:
    body = [
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for metric: input tokens per minute.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}
                ],
            }
        }
    ]
    return httpx.Response(429, json=body)


def test_a_long_retry_delay_in_the_body_fails_at_once():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return gemini_quota_error("56s")

    llm, sleeps = make_llm(handler)
    with pytest.raises(LLMError) as info:
        list(llm.stream([]))
    assert info.value.status == 429 and len(calls) == 1 and sleeps == []


def test_a_short_retry_delay_in_the_body_is_waited_for():
    responses = [gemini_quota_error("2s"), httpx.Response(200, content=sse_body("ok"))]

    llm, sleeps = make_llm(lambda request: responses.pop(0))
    assert "".join(llm.stream([])) == "ok"
    assert sleeps == [2.0]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_the_start_timeout_stops_retrying_a_busy_model():
    clock = FakeClock()
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock.sleep(seconds)

    def handler(request):
        return httpx.Response(503, json={"error": {"message": "high demand"}})

    llm = OpenAICompatibleLLM(
        "http://llm.test/v1",
        "test-model",
        transport=httpx.MockTransport(handler),
        max_retries=10,
        start_timeout=5,
        sleep=sleep,
        clock=clock,
    )
    with pytest.raises(LLMError) as info:
        list(llm.stream([]))
    # Waits of 1 s and 2 s fit in the 5 s budget; the next 4 s wait would not.
    assert sleeps == [1.0, 2.0] and info.value.status == 503


def test_a_model_that_never_starts_answering_times_out():
    clock = FakeClock()

    def handler(request):
        clock.now += 2  # the request hangs until its read timeout
        raise httpx.ReadTimeout("no answer", request=request)

    llm = OpenAICompatibleLLM(
        "http://llm.test/v1",
        "test-model",
        transport=httpx.MockTransport(handler),
        max_retries=5,
        start_timeout=3,
        sleep=clock.sleep,
        clock=clock,
    )
    with pytest.raises(LLMError) as info:
        list(llm.stream([]))
    assert info.value.reason == "it took too long to respond"


@pytest.mark.parametrize("start_timeout, expected_read", [(30, 30.0), (3, 10.0), (None, 60.0)])
def test_each_request_waits_only_as_long_as_the_budget_allows(start_timeout, expected_read):
    seen = {}

    def handler(request):
        seen.update(request.extensions["timeout"])
        return httpx.Response(200, content=sse_body("ok"))

    llm, _ = make_llm(handler, timeout=60, start_timeout=start_timeout)
    assert "".join(llm.stream([])) == "ok"
    assert seen["read"] == pytest.approx(expected_read, abs=0.1)


def test_start_timeout_comes_from_settings(monkeypatch):
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-model")
    monkeypatch.setenv("RAG_LLM_START_TIMEOUT", "20")
    llm = from_settings(Settings())
    assert llm is not None and llm.start_timeout == 20
    llm.close()
    monkeypatch.setenv("RAG_LLM_START_TIMEOUT", "-1")
    with pytest.raises(ValueError, match="RAG_LLM_START_TIMEOUT"):
        Settings().validate()


def test_the_start_timeout_holds_even_when_the_server_keeps_the_request_open():
    import time

    def handler(request):
        time.sleep(2)  # e.g. a server that holds the request while sending keep-alive bytes
        return httpx.Response(200, content=sse_body("too late"))

    llm = OpenAICompatibleLLM(
        "http://llm.test/v1",
        "test-model",
        transport=httpx.MockTransport(handler),
        start_timeout=0.3,
    )
    started = time.monotonic()
    with pytest.raises(LLMError) as info:
        list(llm.stream([]))
    assert time.monotonic() - started < 1.5
    assert info.value.reason == "it took too long to respond"


def test_an_error_event_mid_answer_is_raised_after_the_text_before_it():
    body = (
        sse_body("Half an answer", done=False) + b'data: {"error": {"message": "overloaded"}}\n\n'
    )
    llm, _ = make_llm(lambda request: httpx.Response(200, content=body))
    pieces = []
    with pytest.raises(LLMError, match="overloaded"):
        for piece in llm.stream([]):
            pieces.append(piece)
    assert pieces == ["Half an answer"]

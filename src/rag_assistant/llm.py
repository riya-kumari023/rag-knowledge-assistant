"""Chat models behind the OpenAI-compatible HTTP API.

Ollama, llama.cpp's server, vLLM, LM Studio, Groq, Cerebras, OpenRouter and many others serve the
same `/chat/completions` endpoint, so one small client covers local open models and hosted ones.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple, Protocol

import httpx

log = logging.getLogger(__name__)

Message = dict[str, str]


class LLMError(RuntimeError):
    """The language model could not produce an answer."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retryable: bool = False,
        reason: str = "it returned an error",
    ):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        # A short explanation that is safe to show to users (no URLs or provider messages).
        self.reason = reason


class ChatModel(Protocol):
    name: str

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield the reply as text pieces, in order."""
        ...


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or response.reason_phrase
    error = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(error, dict):
        return str(error.get("message") or error)[:300]
    return str(error)[:300]


def _retry_after(response: httpx.Response) -> str | None:
    """How long the server asks us to wait: the Retry-After header, or the RetryInfo detail
    (e.g. "retryDelay": "56s") that Google's Gemini API puts in the body instead."""
    header = response.headers.get("retry-after")
    if header:
        return header
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', response.text)
    return match.group(1) if match else None


def _error_for(response: httpx.Response) -> LLMError:
    status = response.status_code
    detail = _error_message(response)
    if status in (401, 403):
        return LLMError(
            f"the LLM API rejected the API key ({status}): {detail}",
            status,
            reason="it rejected the API key",
        )
    if status == 404:
        return LLMError(
            f"model or endpoint not found ({status}): {detail}",
            status,
            reason="the configured model was not found",
        )
    if status == 429:
        return LLMError(
            f"the LLM API is rate limiting requests: {detail}",
            status,
            retryable=True,
            reason="its usage limit has been reached for now",
        )
    if status >= 500:
        return LLMError(f"the LLM API failed ({status}): {detail}", status, retryable=True)
    return LLMError(f"the LLM API refused the request ({status}): {detail}", status)


def iter_sse_deltas(lines: Iterable[str]) -> Iterator[str]:
    """Turn the lines of a streamed chat completion (server-sent events) into text pieces.

    Only `delta.content` is used: reasoning that some models send in other fields is skipped.
    """
    for line in lines:
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            log.warning("skipping a stream event that is not JSON: %.200s", data)
            continue
        if event.get("error"):
            error = event["error"]
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise LLMError(f"the LLM API failed mid-answer: {message}")
        for choice in event.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if content:
                yield content


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest end of text that could be the start of tag."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


def strip_thinking(
    pieces: Iterable[str], open_tag="<think>", close_tag="</think>"
) -> Iterator[str]:
    """Drop <think>...</think> sections that reasoning models (Qwen 3, DeepSeek R1, ...) write
    before their answer, even when a tag is split across pieces."""
    buffer = ""
    inside = False
    for piece in pieces:
        buffer += piece
        out: list[str] = []
        while True:
            if inside:
                end = buffer.find(close_tag)
                if end == -1:
                    buffer = buffer[-(len(close_tag) - 1) :]
                    break
                buffer = buffer[end + len(close_tag) :]
                inside = False
            else:
                start = buffer.find(open_tag)
                if start == -1:
                    keep = _partial_suffix(buffer, open_tag)
                    out.append(buffer[: len(buffer) - keep])
                    buffer = buffer[len(buffer) - keep :]
                    break
                out.append(buffer[:start])
                buffer = buffer[start + len(open_tag) :]
                inside = True
        text = "".join(out)
        if text:
            yield text
    if buffer and not inside:
        yield buffer


# Reasoning that models write into the answer text: Qwen 3 and DeepSeek R1 use <think>, Gemma 4
# uses <thought> when its thinking is on.
THINKING_TAGS = (("<think>", "</think>"), ("<thought>", "</thought>"))


def strip_reasoning(pieces: Iterable[str]) -> Iterator[str]:
    """Drop every kind of reasoning section in THINKING_TAGS from a streamed answer."""
    stream = iter(pieces)
    for open_tag, close_tag in THINKING_TAGS:
        stream = strip_thinking(stream, open_tag, close_tag)
    return stream


class _Refused(NamedTuple):
    """A non-200 reply to one request."""

    error: LLMError
    retry_after: str | None


_END = object()


class OpenAICompatibleLLM:
    """Streams chat completions from any server that speaks the OpenAI chat API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_tokens: int = 800,
        temperature: float = 0.1,
        extra: dict[str, Any] | None = None,
        max_retries: int = 2,
        max_retry_wait: float = 10.0,
        start_timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra = dict(extra or {})
        self.max_retries = max_retries
        self.max_retry_wait = max_retry_wait
        # Seconds, across retries, for the model to start answering; None waits as long as
        # the retries take. Free hosted models sometimes hold a request for a minute or more.
        self.start_timeout = start_timeout or None
        self.timeout = timeout
        self._sleep = sleep
        self._clock = clock
        headers = {"Accept": "text/event-stream"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=10.0),
            transport=transport,
        )

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float | None:
        """Seconds to wait before retrying, or None when waiting would take too long."""
        delay = 2.0**attempt
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                pass
        return delay if delay <= self.max_retry_wait else None

    def _too_slow(self) -> LLMError:
        return LLMError(
            f"the LLM did not start answering within {self.start_timeout:g} s",
            retryable=True,
            reason="it took too long to respond",
        )

    def _request(
        self, body: dict[str, Any], timeout: Any, out: queue.Queue, cancel: threading.Event
    ) -> None:
        """One request, run in a worker thread. Puts the text pieces and then _END on `out`, or
        a _Refused reply, or the exception that ended it."""
        try:
            with self._client.stream(
                "POST", "/chat/completions", json=body, timeout=timeout
            ) as response:
                if response.status_code != 200:
                    response.read()
                    out.put(_Refused(_error_for(response), _retry_after(response)))
                    return
                for piece in iter_sse_deltas(response.iter_lines()):
                    if cancel.is_set():
                        return
                    out.put(piece)
            out.put(_END)
        except Exception as exc:  # handed over to stream(), which decides what it means
            out.put(exc)

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            **self.extra,
        }
        deadline = self._clock() + self.start_timeout if self.start_timeout else None

        def can_wait(delay: float) -> bool:
            return deadline is None or self._clock() + delay < deadline

        for attempt in range(self.max_retries + 1):
            timeout = httpx.USE_CLIENT_DEFAULT
            if deadline is not None:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise self._too_slow()
                # The worker's own reads give up after this; the floor keeps an answer that has
                # started from failing on a short pause between tokens.
                read = max(min(self.timeout, remaining), 10.0)
                timeout = httpx.Timeout(read, connect=min(10.0, read))

            # The request runs in a worker thread, so the wait for the first piece ends at the
            # deadline whatever the network does (a server can hold a request open for minutes).
            # An abandoned request ends by itself at its read timeout.
            out: queue.Queue = queue.Queue()
            cancel = threading.Event()
            threading.Thread(
                target=self._request, args=(body, timeout, out, cancel), daemon=True
            ).start()
            produced = False
            try:
                while True:
                    wait = None
                    if deadline is not None and not produced:
                        wait = max(deadline - self._clock(), 0.0)
                    try:
                        item = out.get(timeout=wait)
                    except queue.Empty:
                        raise self._too_slow() from None
                    if item is _END:
                        return
                    if not isinstance(item, str):
                        break
                    produced = True
                    yield item
            finally:
                cancel.set()

            if isinstance(item, _Refused):
                error = item.error
                delay = self._retry_delay(attempt, item.retry_after)
                if (
                    error.retryable
                    and attempt < self.max_retries
                    and delay is not None
                    and can_wait(delay)
                ):
                    log.warning("%s; retrying in %.1fs", error, delay)
                    self._sleep(delay)
                    continue
                raise error
            if isinstance(item, httpx.LocalProtocolError):
                # The request could not even be built, usually because the API key holds a
                # character a header cannot carry. Retrying cannot help, and the error's own
                # text quotes the header, key included, so it is left out of the message.
                raise LLMError(
                    "the request to the LLM could not be built; check RAG_LLM_API_KEY for "
                    "stray characters such as a newline or a space",
                    reason="its settings are invalid",
                ) from None
            if isinstance(item, httpx.TransportError):
                if produced:
                    raise LLMError(
                        f"lost the connection to the LLM mid-answer: {item}",
                        reason="the connection to it was lost",
                    ) from item
                slow = isinstance(item, httpx.TimeoutException)
                if attempt < self.max_retries and can_wait(2.0**attempt):
                    log.warning("could not reach the LLM (%r); retrying", item)
                    self._sleep(2.0**attempt)
                    continue
                if slow and deadline is not None:
                    raise self._too_slow() from item
                raise LLMError(
                    f"could not reach the LLM at {self.base_url}: {item!r}",
                    retryable=True,
                    reason="it took too long to respond" if slow else "it could not be reached",
                ) from item
            raise item  # an LLMError from the stream itself, or an unexpected failure

    def close(self) -> None:
        self._client.close()


def from_settings(settings) -> OpenAICompatibleLLM | None:
    """The configured chat model, or None when no LLM is configured."""
    if not settings.llm_enabled:
        return None
    return OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        extra=settings.llm_extra,
        max_retries=settings.llm_max_retries,
        start_timeout=settings.llm_start_timeout,
    )

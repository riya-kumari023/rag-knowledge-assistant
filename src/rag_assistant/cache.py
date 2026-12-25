"""An in-memory cache of finished answers.

Visitors of a public demo often ask the same questions (the example questions on the page, for a
start). Answering those from memory is instant and keeps the free LLM quota for new questions.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


def normalise_question(question: str) -> str:
    """The question with case, spacing and closing punctuation removed, so that trivially
    different spellings of the same question share one cache entry."""
    return " ".join(question.casefold().split()).rstrip(" ?!.")


class AnswerCache:
    """At most `size` answers, each kept for `ttl` seconds; the least recently used goes first.

    A size or ttl of 0 turns the cache off. Safe to use from many threads.
    """

    def __init__(self, size: int, ttl: float, clock: Callable[[], float] = time.monotonic):
        self.size = size
        self.ttl = ttl
        self._clock = clock
        self._items: OrderedDict[Hashable, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.size > 0 and self.ttl > 0

    def get(self, key: Hashable) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            stored_at, value = item
            if self._clock() - stored_at > self.ttl:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key: Hashable, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._items[key] = (self._clock(), copy.deepcopy(value))
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

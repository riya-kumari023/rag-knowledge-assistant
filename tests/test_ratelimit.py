import pytest

from rag_assistant.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_allows_a_burst_then_refuses_until_tokens_refill():
    clock = Clock()
    limiter = RateLimiter(per_minute=60, burst=3, clock=clock)
    assert [limiter.acquire("ip") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.acquire("ip") == pytest.approx(1.0)  # one token a second
    clock.now += 1.0
    assert limiter.acquire("ip") == 0.0


def test_keys_are_limited_separately():
    limiter = RateLimiter(per_minute=60, burst=1, clock=Clock())
    assert limiter.acquire("a") == 0.0
    assert limiter.acquire("a") > 0
    assert limiter.acquire("b") == 0.0


def test_zero_disables_limiting():
    limiter = RateLimiter(per_minute=0)
    assert all(limiter.acquire("ip") == 0.0 for _ in range(100))


def test_old_keys_are_pruned():
    clock = Clock()
    limiter = RateLimiter(per_minute=60, burst=1, clock=clock, max_keys=2)
    for key in "abc":
        limiter.acquire(key)
    clock.now += 10
    limiter.acquire("d")
    assert len(limiter._buckets) <= 2

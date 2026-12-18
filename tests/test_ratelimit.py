from hybrid_search_rag.ratelimit import RateLimiter, retry_after


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_the_limit_then_says_how_long_to_wait():
    clock = Clock()
    limiter = RateLimiter([(3, 60.0)], clock=clock)
    assert [limiter.acquire() for _ in range(3)] == [None, None, None]
    clock.now += 20
    assert limiter.acquire() == 40.0  # the oldest request leaves the window in 40 s


def test_window_slides():
    clock = Clock()
    limiter = RateLimiter([(2, 60.0)], clock=clock)
    limiter.acquire()
    clock.now += 30
    limiter.acquire()
    clock.now += 30  # the first request is now exactly 60 s old and drops out
    assert limiter.acquire() is None
    assert limiter.acquire() == 30.0


def test_refused_requests_are_not_counted():
    clock = Clock()
    limiter = RateLimiter([(1, 60.0)], clock=clock)
    limiter.acquire()
    for _ in range(5):
        clock.now += 10
        assert limiter.acquire() is not None
    clock.now += 10  # 60 s after the one accepted request, retries did not push it out
    assert limiter.acquire() is None


def test_tightest_window_decides():
    clock = Clock()
    limiter = RateLimiter([(10, 60.0), (2, 86400.0)], clock=clock)
    limiter.acquire()
    limiter.acquire()
    clock.now += 120  # the per-minute window is empty again, the daily one is not
    assert limiter.acquire() == 86400.0 - 120


def test_zero_means_no_limit():
    limiter = RateLimiter([(0, 60.0), (0, 86400.0)])
    assert not limiter.enabled
    assert all(limiter.acquire() is None for _ in range(1000))


def test_retry_after_is_whole_seconds_and_at_least_one():
    assert retry_after(0.2) == "1"
    assert retry_after(40.0) == "40"
    assert retry_after(40.1) == "41"

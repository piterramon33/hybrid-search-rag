"""A sliding-window request limit for the routes that spend paid API calls.

Each /query costs a Cohere embedding, a Cohere rerank and a Claude call; /search the first two;
/ingest an embedding per changed chunk. The limit is shared by every caller of one process: with
a single RAG_API_KEY there is no per-client identity to split it by, and what it protects is the
account's quota, which every caller draws from. Each Uvicorn worker keeps its own count.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Allows at most `limit` requests in any `window` seconds, for each (limit, window) pair."""

    def __init__(self, limits: list[tuple[int, float]], clock: Callable[[], float] = time.monotonic):
        self._windows = [(limit, window, deque()) for limit, window in limits if limit > 0]
        self._clock = clock
        self._lock = threading.Lock()  # sync routes run in a thread pool

    @property
    def enabled(self) -> bool:
        return bool(self._windows)

    def acquire(self) -> float | None:
        """Record a request and return None, or return the seconds to wait if it is over a limit.

        A refused request is not recorded, so a client that keeps retrying does not push its own
        wait further out.
        """
        with self._lock:
            now = self._clock()
            wait = 0.0
            for limit, window, stamps in self._windows:
                while stamps and stamps[0] <= now - window:
                    stamps.popleft()
                if len(stamps) >= limit:
                    wait = max(wait, stamps[0] + window - now)
            if wait > 0:
                return wait
            for _, _, stamps in self._windows:
                stamps.append(now)
            return None


def retry_after(seconds: float) -> str:
    """The Retry-After header value: whole seconds, never 0."""
    return str(max(1, math.ceil(seconds)))

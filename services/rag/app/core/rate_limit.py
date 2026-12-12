"""Rate limits: at most `limit` actions per `window` seconds for each key (a user, an email, an
address), counted over a sliding window in process memory.

So with several RAG service instances each counts on its own; that's fine for one instance (the
default deployment). A limit of 0 turns it off.
"""

import time
from collections import deque


class RateLimiter:
    def __init__(self, limit: int, window: float, clock=time.monotonic):
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._calls = 0

    def hit(self, key: str, cost: int = 1) -> float | None:
        """Record `cost` actions for `key`. None if allowed; otherwise the seconds to wait (and
        nothing is recorded)."""
        if self.limit <= 0:
            return None
        now = self._clock()
        self._calls += 1
        if self._calls % 1000 == 0:
            self._forget_idle(now)
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        if len(hits) + cost > self.limit:
            if not hits or cost > self.limit:
                return self.window
            # Wait until enough old actions leave the window.
            return max(0.0, hits[min(len(hits) - 1, len(hits) + cost - self.limit - 1)] + self.window - now)
        hits.extend([now] * cost)
        return None

    def wait(self, key: str) -> float | None:
        """Like hit(key) but records nothing: None if one more action is allowed now."""
        if self.limit <= 0 or key not in self._hits:
            return None
        hits, now = self._hits[key], self._clock()
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        return None if len(hits) < self.limit else max(0.0, hits[0] + self.window - now)

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, hits in self._hits.items() if not hits or hits[-1] <= now - self.window]:
            del self._hits[key]

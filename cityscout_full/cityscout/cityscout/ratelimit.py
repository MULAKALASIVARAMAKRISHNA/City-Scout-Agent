"""Sliding-window limiter (requests + tokens per minute) so free-tier 429s are avoided, not just retried."""
import time
from collections import deque


class RateLimiter:
    def __init__(self, rpm: int, tpm: int, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.events: deque[tuple[float, int]] = deque()     # (time, tokens)

    def _trim(self, now):
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()

    def acquire(self, est_tokens: int) -> float:
        """Block until one more request of ~est_tokens fits in the window. Returns seconds waited."""
        waited = 0.0
        est_tokens = min(est_tokens, self.tpm)              # a single oversize call must still be possible
        while True:
            now = self.clock()
            self._trim(now)
            used = sum(t for _, t in self.events)
            if len(self.events) < self.rpm and used + est_tokens <= self.tpm:
                self.events.append((now, est_tokens))
                return waited
            wait = max(0.5, 60 - (now - self.events[0][0]))
            self.sleep(wait)
            waited += wait

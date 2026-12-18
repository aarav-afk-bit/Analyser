"""
A small thread-safe in-memory cache with per-entry expiry and a size cap.

The API used plain dicts, which never dropped anything: every distinct request (each uploaded option chain
is a distinct key, up to 600 KB) kept its full result in memory until the process restarted. On a 512 MB
instance that is a slow leak. This cache evicts expired entries, keeps at most `max_entries` (least recently
used goes first), hashes long keys, and counts hits and misses for /api/health.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any, Callable


class TTLCache:
    def __init__(self, max_entries: int = 64, clock: Callable[[], float] = time.time):
        self.max_entries = max_entries
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, float, Any]] = OrderedDict()   # key -> (stored, ttl, value)
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0

    @staticmethod
    def make_key(raw: str) -> str:
        return raw if len(raw) <= 256 else "sha256:" + hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str, max_age: float | None = None):
        """The cached value, or None if absent or older than its TTL (or `max_age`, if given and shorter)."""
        key = self.make_key(key)
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            stored, ttl, value = item
            age = self._clock() - stored
            if age >= ttl or (max_age is not None and age >= max_age):
                if age >= ttl:
                    del self._data[key]
                    self.evictions += 1
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl: float) -> None:
        key = self.make_key(key)
        with self._lock:
            self._data[key] = (self._clock(), float(ttl), value)
            self._data.move_to_end(key)
            self._purge()

    def pop(self, key: str) -> None:
        with self._lock:
            self._data.pop(self.make_key(key), None)

    def _purge(self) -> None:
        now = self._clock()
        for k in [k for k, (s, t, _) in self._data.items() if now - s >= t]:
            del self._data[k]
            self.evictions += 1
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)
            self.evictions += 1

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._data)

    def stats(self) -> dict:
        n = len(self)
        total = self.hits + self.misses
        return {"entries": n, "max_entries": self.max_entries, "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "hit_rate": round(self.hits / total, 3) if total else None}

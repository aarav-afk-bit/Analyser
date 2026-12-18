"""Bounded TTL cache used by the API."""
import threading

from ttl_cache import TTLCache


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_expiry_and_max_age():
    clk = Clock()
    c = TTLCache(max_entries=10, clock=clk)
    c.set("a", 1, ttl=300)
    assert c.get("a") == 1
    clk.t += 90
    assert c.get("a", max_age=60) is None        # too old for a live request ...
    assert c.get("a") == 1                       # ... but still fine for an end-of-day one
    clk.t += 300
    assert c.get("a") is None and len(c) == 0


def test_lru_cap_and_stats():
    c = TTLCache(max_entries=3, clock=Clock())
    for k in "abc":
        c.set(k, k, ttl=60)
    c.get("a")                                   # a is now most recently used
    c.set("d", "d", ttl=60)
    assert c.get("b") is None and c.get("a") == "a" and len(c) == 3
    s = c.stats()
    assert s["entries"] == 3 and s["evictions"] == 1 and s["hits"] == 2 and s["misses"] == 1


def test_long_keys_are_hashed():
    c = TTLCache(clock=Clock())
    big = "x" * 600_000
    c.set(big, 1, ttl=60)
    assert c.get(big) == 1
    assert all(len(k) < 100 for k in c._data)


def test_expired_entries_are_purged_on_write():
    clk = Clock()
    c = TTLCache(max_entries=100, clock=clk)
    for i in range(50):
        c.set(str(i), i, ttl=10)
    clk.t += 11
    c.set("new", 1, ttl=10)
    assert len(c._data) == 1


def test_thread_safety():
    c = TTLCache(max_entries=20)

    def work(n):
        for i in range(500):
            c.set(f"{n}-{i % 30}", i, ttl=60)
            c.get(f"{n}-{(i * 7) % 30}")

    ts = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(c) <= 20

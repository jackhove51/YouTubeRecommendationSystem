"""
Streaming data structures: reservoir sampler, Bloom filter, count-min sketch.
All hashing is deterministic (blake2b).
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
import random


def _hash_pair(item: str) -> tuple[int, int]:
    digest = hashlib.blake2b(item.encode("utf-8"), digest_size=16).digest()
    h1 = int.from_bytes(digest[:8], "little")
    h2 = int.from_bytes(digest[8:], "little") | 1  # odd, so it cycles through positions
    return h1, h2


class ReservoirSampler:
    """Algorithm R: a uniform random sample of size k from a stream of unknown length."""

    def __init__(self, k: int, seed: int = 42):
        self.k = k
        self.rng = random.Random(seed)
        self.sample: list = []
        self.seen = 0

    def add(self, item) -> None:
        self.seen += 1
        if len(self.sample) < self.k:
            self.sample.append(item)
        else:
            j = self.rng.randrange(self.seen)  # 0 .. seen-1
            if j < self.k:
                self.sample[j] = item


class BloomFilter:
    """Set membership with no false negatives and a tunable false-positive rate."""

    def __init__(self, capacity: int, fp_rate: float = 0.01):
        self.capacity = capacity
        self.fp_rate = fp_rate
        self.num_bits = math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2))
        self.num_hashes = max(1, round(self.num_bits / capacity * math.log(2)))
        self.bits = bytearray((self.num_bits + 7) // 8)
        self.count = 0  # items added that were not already present

    def _positions(self, item: str) -> list[int]:
        h1, h2 = _hash_pair(item)
        return [(h1 + i * h2) % self.num_bits for i in range(self.num_hashes)]

    def __contains__(self, item: str) -> bool:
        return all((self.bits[p >> 3] >> (p & 7)) & 1 for p in self._positions(item))

    def add(self, item: str) -> bool:
        """Add item. Returns True if it was (probably) already present."""
        positions = self._positions(item)
        seen = all((self.bits[p >> 3] >> (p & 7)) & 1 for p in positions)
        for p in positions:
            self.bits[p >> 3] |= 1 << (p & 7)
        if not seen:
            self.count += 1
        return seen

    def expected_fp_rate(self) -> float:
        """Theoretical false-positive rate given the items inserted so far."""
        return (1 - math.exp(-self.num_hashes * self.count / self.num_bits)) ** self.num_hashes

    @property
    def size_kb(self) -> float:
        return len(self.bits) / 1024


class CountMinSketch:
    """Approximate frequency counts. Never underestimates; overestimates by at most
    epsilon * total with probability at least 1 - delta."""

    def __init__(self, epsilon: float = 0.001, delta: float = 0.01):
        self.epsilon = epsilon
        self.delta = delta
        self.width = math.ceil(math.e / epsilon)
        self.depth = math.ceil(math.log(1 / delta))
        self.table = np.zeros((self.depth, self.width), dtype=np.int64)
        self.total = 0

    def _columns(self, item: str) -> list[int]:
        h1, h2 = _hash_pair(item)
        return [(h1 + i * h2) % self.width for i in range(self.depth)]

    def add(self, item: str, count: int = 1) -> None:
        for row, col in enumerate(self._columns(item)):
            self.table[row, col] += count
        self.total += count

    def estimate(self, item: str) -> int:
        return int(min(self.table[row, col] for row, col in enumerate(self._columns(item))))

    @property
    def size_kb(self) -> float:
        return self.table.nbytes / 1024
"""Two-level software cache with FIFO, LRU and LFU eviction."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]
    tokens: int | None = None  # Reported by Gemini; None for the demo.
    retrieval_similarity: float | None = None
    retrieval_rejected: bool = False


@dataclass
class Entry:
    answer: Answer
    vector: np.ndarray
    created: int
    last_used: int
    frequency: int = 1


class CacheManager:
    def __init__(self, policy="LRU", max_entries=8,
                 l1_capacity=3, threshold=0.90, semantic=True):
        if policy not in {"FIFO", "LRU", "LFU"}:
            raise ValueError("Choose FIFO, LRU or LFU")
        if min(max_entries, l1_capacity) < 1:
            raise ValueError("Cache capacities must be positive")
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.policy = policy
        self.max_entries = max_entries
        self.l1_capacity = l1_capacity
        self.threshold = threshold
        self.semantic = semantic
        self.clear()

    def clear(self):
        self.l1 = OrderedDict()  # Small hot cache of references to L2 entries.
        self.l2 = {}             # Owns the answers and embeddings.
        self.evictions = 0
        self.clock = 0

    def _touch(self, key, entry):
        """Update usage information and promote the original key into L1."""
        self.clock += 1
        entry.last_used = self.clock
        entry.frequency += 1
        self._promote(key, entry)

    def _promote(self, key, entry):
        self.l1[key] = entry  # Reference, not a duplicate answer.
        self.l1.move_to_end(key)
        if len(self.l1) > self.l1_capacity:
            self.l1.popitem(last=False)

    def lookup_exact(self, key):
        entry = self.l1.get(key)
        if entry is not None:
            level = "L1 EXACT"
        else:
            entry = self.l2.get(key)
            if entry is None:
                return None
            level = "L2 EXACT"
        self._touch(key, entry)
        return entry.answer, level

    def best_match(self, vector):
        """Measure the best cache similarity, even if it is below the threshold."""
        if not self.l2 or not np.any(vector):
            return None

        # Normalized vectors: dot product equals cosine similarity.
        scores = [
            (float(np.dot(entry.vector, vector)), key)
            for key, entry in self.l2.items()
            if np.any(entry.vector)
        ]
        scores = [(score, key) for score, key in scores if np.isfinite(score)]
        if not scores:
            return None

        score, key = max(scores, key=lambda pair: pair[0])
        return float(np.clip(score, -1, 1)), key

    def reuse_semantic_match(self, match):
        """Reuse the candidate only if semantic caching and its threshold permit."""
        if not self.semantic or match is None:
            return None

        score, best_key = match
        if score < self.threshold:
            return None

        self._touch(best_key, self.l2[best_key])
        return self.l2[best_key].answer, score, best_key

    def lookup_semantic(self, vector):
        return self.reuse_semantic_match(self.best_match(vector))

    def _evict(self):
        if self.policy == "FIFO":
            victim = min(self.l2, key=lambda k: self.l2[k].created)
        elif self.policy == "LRU":
            victim = min(self.l2, key=lambda k: self.l2[k].last_used)
        else:
            # Least frequent first; least recent breaks ties.
            victim = min(self.l2, key=lambda k: (
                self.l2[k].frequency, self.l2[k].last_used))
        self.l2.pop(victim)
        self.l1.pop(victim, None)  # Keep both levels consistent.
        self.evictions += 1

    def put(self, key, answer, vector):
        """Store only a new cache miss. Evict when L2 reaches its entry limit."""
        vector = np.array(vector, dtype=np.float32, copy=True)
        if key in self.l2:
            self.l2.pop(key)
            self.l1.pop(key, None)
        while len(self.l2) >= self.max_entries:
            self._evict()
        self.clock += 1
        self.l2[key] = Entry(answer, vector, self.clock, self.clock)
        self._promote(key, self.l2[key])

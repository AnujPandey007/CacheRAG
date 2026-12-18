"""Small UI-independent helpers for the Streamlit dashboard."""
from dataclasses import dataclass
from statistics import mean

from benchmark import run
from cache import CacheManager


@dataclass(frozen=True)
class Settings:
    live: bool = False
    policy: str = "LRU"
    capacity: int = 8
    l1_capacity: int = 3
    threshold: float = 0.90
    semantic: bool = True
    retrieval_enabled: bool = True
    retrieval_threshold: float = 0.25

    def retrieval_cutoff(self):
        return self.retrieval_threshold if self.retrieval_enabled else None

    def make_cache(self, policy=None):
        return CacheManager(
            policy=policy or self.policy,
            max_entries=self.capacity,
            l1_capacity=self.l1_capacity,
            threshold=self.threshold,
            semantic=self.semantic,
        )


def summarize(history):
    """Compute chat metrics from successful requests in the current session."""
    results = [result for _, result in history]
    total = len(results)
    misses = sum(result.stage == "MISS" for result in results)
    tokens = [result.new_tokens for result in results]
    return {
        "queries": total,
        "hits": total - misses,
        "misses": misses,
        "generation_calls": sum(
            result.stage == "MISS" and not result.answer.retrieval_rejected
            for result in results
        ),
        "hit_rate": 100 * (total - misses) / total if total else 0,
        "avg_latency": mean(result.latency_ms for result in results) if total else 0,
        "tokens": sum(tokens) if all(t is not None for t in tokens) else None,
    }


def compare_policies(rag, settings):
    """Each policy gets an empty private cache. The chat cache is untouched."""
    rows = [run(rag, None, "NO CACHE")]
    for policy in ("FIFO", "LRU", "LFU"):
        rows.append(run(rag, settings.make_cache(policy), policy))
    return rows


def cache_entries(cache):
    """Readable snapshots; never expose the full embedding or answer."""
    return [
        {
            "Query": key,
            "L1 resident": "Yes" if key in cache.l1 else "No",
            "Access count": entry.frequency,
            "Insertion order": entry.created,
            "Last access": entry.last_used,
        }
        for key, entry in cache.l2.items()
    ]


def semantic_matches(history, cache):
    """Record semantic hits in the inspector without creating cache entries."""
    return [
        {
            "Similar question": question,
            "Matched cached question": result.matched_query,
            "Cosine similarity": round(result.similarity, 3),
            "Storage": "Not stored separately — answer reused",
            "Matched key currently in L2": (
                "Yes" if result.matched_query in cache.l2 else "No"
            ),
        }
        for question, result in history
        if result.stage == "L2 SEMANTIC"
    ]

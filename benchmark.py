"""Compare cache policies on an identical query sequence."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from main import Assistant, DOCUMENTS, add_options, make_cache
from rag import RAGEngine

# Includes repeats, a reordered paraphrase and unrelated topics.
QUERIES = [
    "Explain deadlock in OS.",
    "Explain deadlock in OS.",
    "In OS explain deadlock.",
    "What is a page fault?",
    "What is TCP congestion control?",
    "Explain deadlock in OS.",
    "Explain spatial locality.",
    "What is a page fault?",
    "Explain LRU replacement.",
    "What is TCP congestion control?",
    "Explain deadlock in OS.",
    "What is a page fault?",
    "Explain LRU replacement.",
    "In OS explain deadlock.",
]


def run(rag, cache, policy):
    assistant = Assistant(rag, cache)
    results = [assistant.ask(q) for q in QUERIES]
    misses = sum(r.stage == "MISS" for r in results)
    tokens = [r.new_tokens for r in results]
    return {
        "policy": policy,
        "queries": len(results),
        "hit_rate_pct": round(100 * (len(results) - misses) / len(results), 2),
        "l1_hits": sum(r.stage == "L1 EXACT" for r in results),
        "l2_exact_hits": sum(r.stage == "L2 EXACT" for r in results),
        "semantic_hits": sum(r.stage == "L2 SEMANTIC" for r in results),
        "generation_calls": sum(
            r.stage == "MISS" and not r.answer.retrieval_rejected
            for r in results
        ),
        "avg_latency_ms": round(mean(r.latency_ms for r in results), 3),
        "new_llm_tokens": sum(tokens) if all(t is not None for t in tokens) else "N/A",
        "evictions": cache.evictions if cache else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="CacheRAG policy benchmark")
    add_options(parser)
    parser.set_defaults(capacity=3, l1_capacity=2)
    parser.add_argument("--output", default="benchmark_results.csv")
    args = parser.parse_args()
    if args.live:
        print("LIVE benchmark: up to", len(QUERIES) * 4, "Gemini generation calls.")
        if input("Continue? [y/N] ").strip().lower() != "y":
            return
    else:
        print("OFFLINE benchmark: generation_calls count mock responses, not LLM API requests.")
    rag = RAGEngine(
        DOCUMENTS, args.live,
        None if args.no_retrieval_threshold else args.retrieval_threshold,
    )
    rows = [run(rag, None, "NO CACHE")]
    rows.extend(run(rag, make_cache(args, p), p) for p in ("FIFO", "LRU", "LFU"))
    print()
    print(f"{'Policy':<10} {'Hit %':>8} {'Calls':>7} {'Avg ms':>10} "
          f"{'Evicted':>8} {'Tokens':>10}")
    for row in rows:
        print(f"{row['policy']:<10} {row['hit_rate_pct']:>8.2f} "
              f"{row['generation_calls']:>7} {row['avg_latency_ms']:>10.3f} "
              f"{row['evictions']:>8} "
              f"{row['new_llm_tokens']:>10}")
    path = Path(args.output)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved", path)


if __name__ == "__main__":
    main()

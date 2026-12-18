"""CacheRAG command-line application."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from cache import Answer, CacheManager
from rag import RAGEngine

DOCUMENTS = Path(__file__).with_name("documents")


@dataclass
class Result:
    answer: Answer
    stage: str
    latency_ms: float
    new_tokens: int | None
    similarity: float | None = None
    matched_query: str | None = None


class Assistant:
    def __init__(self, rag, cache=None):
        self.rag = rag
        self.cache = cache

    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        start = perf_counter()

        def result(answer, stage, tokens, score=None, matched=None):
            return Result(answer, stage, (perf_counter() - start) * 1000,
                          tokens, score, matched)

        if self.cache is not None:
            hit = self.cache.lookup_exact(question)
            if hit:
                answer, level = hit
                return result(answer, level, 0, 1.0, question)

        vector = self.rag.embed(question)
        candidate = None
        if self.cache is not None:
            candidate = self.cache.best_match(vector)
            hit = self.cache.reuse_semantic_match(candidate)
            if hit:
                answer, score, original = hit
                return result(answer, "L2 SEMANTIC", 0, score, original)

        # Cache miss: preserve the best comparison score for the dashboard.
        answer = self.rag.generate(question, vector)
        if self.cache is not None and not answer.retrieval_rejected:
            self.cache.put(question, answer, vector)

        score, original = candidate if candidate is not None else (None, None)
        return result(answer, "MISS", answer.tokens, score, original)

    def reload(self):
        # Reload documents first; only clear the cache after successful reload.
        self.rag.reload()
        if self.cache is not None:
            self.cache.clear()


def add_options(parser):
    parser.add_argument("--live", action="store_true",
                        help="Use Gemini embeddings and Gemini generation")
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--l1-capacity", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--retrieval-threshold", type=float, default=0.25)
    parser.add_argument("--no-retrieval-threshold", action="store_true")
    parser.add_argument("--exact-only", action="store_true",
                        help="Disable approximate semantic matches")


def make_cache(args, policy):
    return CacheManager(policy=policy, max_entries=args.capacity,
                        l1_capacity=args.l1_capacity, threshold=args.threshold,
                        semantic=not args.exact_only)


def main():
    parser = argparse.ArgumentParser(description="CacheRAG interactive demo")
    add_options(parser)
    parser.add_argument("--policy", choices=["FIFO", "LRU", "LFU"], default="LRU")
    args = parser.parse_args()
    try:
        assistant = Assistant(
            RAGEngine(DOCUMENTS, args.live,
                      None if args.no_retrieval_threshold else args.retrieval_threshold),
            make_cache(args, args.policy),
        )
    except ValueError as error:
        parser.error(str(error))
    print("Mode:", "LIVE Gemini" if args.live else "OFFLINE demo (not an LLM)")
    print("Commands: /stats, /reload, /exit")
    try:
        while True:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question == "/exit":
                break
            if question == "/reload":
                assistant.reload()
                print("Documents reloaded; both cache levels cleared.")
                continue
            if question == "/stats":
                c = assistant.cache
                print(f"L1 keys: {len(c.l1)}, L2 entries: {len(c.l2)}, "
                      f"evictions: {c.evictions}")
                continue
            try:
                r = assistant.ask(question)
                print(f"[{r.stage} | {r.latency_ms:.2f} ms | "
                      f"new tokens: {r.new_tokens if r.new_tokens is not None else 'N/A'}]")
                if r.similarity is not None:
                    print(f"Best cache comparison: {r.matched_query!r} (similarity {r.similarity:.3f})")
                else:
                    print("Cache similarity: N/A (no comparable cached question)")
                if r.stage == "MISS":
                    score = r.answer.retrieval_similarity
                    print("Retrieval similarity:", f"{score:.3f}" if score is not None else "N/A")
                else:
                    print("Retrieval similarity: not recomputed (cache hit)")
                print(r.answer.text)
                print("Retrieved sources:", ", ".join(r.answer.sources))
            except Exception as error:
                print("Request failed:", error)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()

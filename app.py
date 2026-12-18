"""Launch with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from dashboard import Settings, cache_entries, compare_policies, semantic_matches, summarize
from main import Assistant, DOCUMENTS
from rag import RAGEngine

st.set_page_config(
    page_title="CacheRAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Hide hamburger menu */
    #MainMenu,
    [data-testid="stMainMenu"] {
        display: none !important;
    }

    @media (min-width: 769px) {

        /* Remove default Streamlit header */
        [data-testid="stHeader"] {
            display: none !important;
        }

        /* Reduce main content spacing */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 1rem !important;
        }

        /* Reduce sidebar top spacing */
        [data-testid="stSidebarUserContent"],
        [data-testid="stSidebar"] .e1fqkh3o4 {
            padding-top: 1rem !important;
        }

        /* Hide sidebar collapse button */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebar"] button[kind="header"] {
            display: none !important;
        }
    }
</style>
""", unsafe_allow_html=True)

def reset_activity():
    st.session_state.history = []
    st.session_state.benchmark_rows = None


def apply_settings(settings):
    """Create a new empty cache; reuse the RAG index if the mode is unchanged."""
    if "assistant" in st.session_state and settings.live == st.session_state.settings.live:
        rag = st.session_state.assistant.rag
    else:
        rag = RAGEngine(
            DOCUMENTS,
            live=settings.live,
            retrieval_threshold=settings.retrieval_cutoff(),
        )
    rag.set_retrieval_threshold(settings.retrieval_cutoff())
    assistant = Assistant(rag, settings.make_cache())
    st.session_state.assistant = assistant
    st.session_state.settings = settings
    reset_activity()


if "assistant" not in st.session_state:
    apply_settings(Settings())


with st.sidebar:
    st.header("Configuration")
    saved = st.session_state.settings
    
    with st.form("settings_form"):

        mode = st.radio(
            "Engine",
            ["Offline demo", "Live Gemini"],
            index=int(saved.live)
        )

        policy = st.selectbox(
            "Eviction policy",
            ["FIFO", "LRU", "LFU"],
            index=["FIFO", "LRU", "LFU"].index(saved.policy)
        )

        l1_capacity = st.number_input(
            "L1 maximum entries", 1, 100, saved.l1_capacity
        )

        capacity = st.number_input(
            "L2 maximum entries", 1, 100, saved.capacity
        )

        semantic = st.checkbox(
            "Enable semantic cache",
            value=saved.semantic
        )

        retrieval_enabled = st.checkbox(
            "Enable retrieval threshold",
            value=True,
            key="retrieval_threshold_toggle"
        )

        threshold = st.slider(
            "Cache similarity threshold",
            0.50, 1.00, saved.threshold,
            step=0.01
        )

        apply = st.form_submit_button("Apply & reset")

    if apply:
        if l1_capacity > capacity:
            st.error("L1 capacity must not exceed L2 capacity.")
        else:
            try:
                with st.spinner("Preparing the engine..."):
                    apply_settings(Settings(
                        live=(mode == "Live Gemini"),
                        policy=policy,
                        capacity=int(capacity),
                        l1_capacity=int(l1_capacity),
                        threshold=threshold,
                        semantic=semantic,
                        retrieval_enabled=retrieval_enabled,
                        retrieval_threshold=0.25
                    ))

                st.success("Configuration applied. Cache and history cleared.")

            except Exception as error:
                st.error(f"Could not apply settings: {error}")
    st.caption("Live mode uses the API key and model ID configured in .env.")
    st.markdown("---")
    if st.button("Clear cache & history"):
        st.session_state.assistant.cache.clear()
        reset_activity()
        st.success("Cache cleared.")
    if st.button("Reload knowledge base"):
        try:
            st.session_state.assistant.reload()
            reset_activity()
            st.success("Documents reloaded; cache cleared.")
        except Exception as error:
            st.error(f"Reload failed: {error}")
    st.markdown("---")
    st.caption("Knowledge base")
    for document in sorted(DOCUMENTS.glob("*.txt")):
        st.write(document.name)


assistant = st.session_state.assistant
settings = st.session_state.settings
cache = assistant.cache

st.title("CacheRAG")
st.caption(
    f"{'Live Gemini' if settings.live else 'Offline demo'}  ·  "
    f"{settings.policy} eviction  ·  "
    f"{'Semantic + exact' if settings.semantic else 'Exact only'} caching"
)

if not settings.live:
    st.info("Offline mode retrieves text using deterministic word embeddings. No LLM calls or model downloads.")

ask_tab, cache_tab, benchmark_tab = st.tabs(["Ask", "Cache inspector", "Benchmark"])

with ask_tab:
    st.subheader("Ask the knowledge base")
    with st.form("query_form", clear_on_submit=True):
        query = st.text_input("Your question", placeholder="How does deadlock occur in an operating system?")
        submit = st.form_submit_button("Ask")
    st.caption("Quick tests — ask the same question twice, then try the reordered version.")
    example_columns = st.columns(3)
    examples = [
        ("Deadlock", "Explain deadlock in OS."),
        ("Similar question", "In OS explain deadlock."),
        ("TCP congestion", "What is TCP congestion control?"),
    ]
    pending = query.strip() if submit else None
    for column, (label, example) in zip(example_columns, examples):
        if column.button(label):
            pending = example
    if submit and not pending:
        st.warning("Enter a question first.")
    if pending:
        try:
            with st.spinner("Checking cache and retrieving an answer..."):
                result = assistant.ask(pending)
            st.session_state.history.append((pending, result))
        except Exception as error:
            st.error(f"Request failed: {error}")

    totals = summarize(st.session_state.history)
    columns = st.columns(4)
    columns[0].metric("Queries", totals["queries"])
    columns[1].metric("Cache hit rate", f"{totals['hit_rate']:.1f}%")
    columns[2].metric("Generation calls", totals["generation_calls"])
    columns[3].metric("Average latency", f"{totals['avg_latency']:.2f} ms")
    if settings.live:
        tokens = totals["tokens"]
        st.caption(f"New LLM tokens: {tokens if tokens is not None else 'N/A (provider did not report usage)'}")
    else:
        st.caption("Generation calls in offline mode count retrieved demo responses, not real LLM requests.")

    if st.session_state.history:
        st.subheader("Responses")
        for index, (question, result) in enumerate(reversed(st.session_state.history)):
            with st.expander(question, expanded=(index == 0)):
                if result.stage == "MISS" and result.answer.retrieval_rejected:
                    st.warning("CACHE MISS — retrieval rejected")
                elif result.stage == "MISS":
                    st.warning("CACHE MISS — retrieval and response")
                else:
                    st.success(result.stage + " — cached answer")

                st.markdown(result.answer.text)

                # Cache comparison: show scores on hits and misses.
                if result.stage in ("L1 EXACT", "L2 EXACT"):
                    st.caption("Cache similarity: 1.000 (exact text match; no embedding call)")
                elif result.similarity is None:
                    st.caption("Cache similarity: N/A (no comparable cached question)")
                else:
                    st.caption(
                        f"Cache similarity: {result.similarity:.3f} | "
                        f"Threshold: {settings.threshold:.2f} | "
                        f"Best cached question: {result.matched_query}"
                    )
                    if result.stage == "L2 SEMANTIC":
                        st.caption("Answer reused; similar question not stored separately.")
                    elif not settings.semantic:
                        st.caption("Semantic cache disabled; answer was not reused.")
                    else:
                        st.caption("Below cache threshold; answer was not reused.")

                # Retrieval comparison: only performed on cache misses.
                if result.stage == "MISS":
                    score = result.answer.retrieval_similarity
                    cutoff = settings.retrieval_cutoff()
                    cutoff_text = f"{cutoff:.2f}" if cutoff is not None else "Disabled"
                    score_text = f"{score:.3f}" if score is not None else "N/A"
                    st.caption(f"Document similarity: {score_text} | Retrieval threshold: {cutoff_text}")
                    if result.answer.retrieval_rejected:
                        st.caption("No accepted document; no generation call or cache entry.")
                else:
                    score = result.answer.retrieval_similarity
                    original = f" (original retrieval score: {score:.3f})" if score is not None else ""
                    st.caption("Document similarity: not recomputed — cache hit" + original)

                st.caption(
                    f"Latency: {result.latency_ms:.2f} ms | "
                    f"New tokens: {result.new_tokens if result.new_tokens is not None else 'N/A'} | "
                    f"Sources: {', '.join(result.answer.sources)}"
                )
    else:
        st.caption("Your responses and cache outcomes will appear here after you ask a question.")

with cache_tab:
    st.subheader("Cache hierarchy")
    left, right = st.columns(2)
    with left:
        st.metric("L1 hot entries", f"{len(cache.l1)} / {cache.l1_capacity}")
        st.progress(len(cache.l1) / cache.l1_capacity)
        st.caption("Exact-match index; references to L2, not duplicate answer storage.")
    with right:
        st.metric("L2 stored entries", f"{len(cache.l2)} / {cache.max_entries}")
        st.progress(len(cache.l2) / cache.max_entries)
        st.caption("Owns answers and embeddings. Supports exact and semantic lookup.")
    st.metric("L2 evictions", cache.evictions)
    st.subheader("Stored unique entries")
    st.caption("Accepted cache misses create new entries. Exact and semantic hits reuse stored answers.")
    entries = cache_entries(cache)
    if entries:
        st.dataframe(pd.DataFrame(entries), use_container_width=True)
    else:
        st.info("The cache is empty. Ask a question to populate it.")

    st.subheader("Similar questions — not stored")
    st.caption("History of semantic matches. These requests count as cache hits, not additional stored entries.")
    matches = semantic_matches(st.session_state.history, cache)
    if matches:
        st.dataframe(pd.DataFrame(matches), use_container_width=True)
    else:
        st.info("No semantic matches yet. Ask the Deadlock question, then the Similar question.")

with benchmark_tab:
    st.subheader("Compare eviction policies")
    st.write("Run the same 14-query sequence against four isolated configurations: no cache, FIFO, LRU and LFU.")
    st.caption(f"Each policy starts empty with your applied capacities: L1 {settings.l1_capacity}, L2 {settings.capacity}.")
    if st.button("Run benchmark"):
        try:
            with st.spinner("Running benchmark..."):
                rows = compare_policies(assistant.rag, settings)
            st.session_state.benchmark_rows = rows
        except Exception as error:
            st.error(f"Benchmark failed: {error}")
    rows = st.session_state.benchmark_rows
    if rows is not None:
        frame = pd.DataFrame(rows)
        a, b = st.columns(2)
        with a:
            st.markdown("**Cache hit rate (%)**")
            st.bar_chart(frame.set_index("policy")[["hit_rate_pct"]])
        with b:
            st.markdown("**Generation calls (lower is better)**")
            st.bar_chart(frame.set_index("policy")[["generation_calls"]])
        st.markdown("**Average latency (ms)**")
        st.bar_chart(frame.set_index("policy")[["avg_latency_ms"]])
        st.caption("Single-run timings vary by workload. Semantic hits should be evaluated for answer correctness.")

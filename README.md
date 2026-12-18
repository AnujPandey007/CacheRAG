# CacheRAG

CacheRAG is a cache-aware question-answering system that combines a two-level software response cache with Retrieval-Augmented Generation (RAG). It reduces redundant retrieval and LLM generation by reusing answers to exact and sufficiently similar queries.

## Features

- L1 hot cache and L2 response cache with configurable entry limits.
- Exact matching and cosine-similarity-based semantic caching.
- FIFO, LRU, and LFU eviction policies for L2.
- Optional document retrieval threshold (0.25 in the dashboard).
- Streamlit dashboard for queries, similarity scores, cache inspection, and benchmarking.
- Offline extractive demo and online Gemini-powered RAG.

## Tech Stack

Python, NumPy, LangChain, Streamlit, Pandas, Google Gemini API.

## Architecture

```mermaid
flowchart TD
    Q[User question] --> L1{L1 exact hit?}
    L1 -->|Yes| A[Return cached answer]
    L1 -->|No| L2{L2 exact hit?}
    L2 -->|Yes| A
    L2 -->|No| E[Embed query]
    E --> S{Semantic cache hit?}
    S -->|Yes| A
    S -->|No| R[Retrieve relevant documents]
    R --> T{Pass optional relevance cutoff?}
    T -->|No| N[No relevant information found]
    T -->|Yes| G[Return offline text or generate with Gemini]
    G --> C[Cache answer in L2 and promote to L1]
    C --> O[Display answer]
```

L1 holds references to recently accessed L2 entries, not duplicate answers. L2 stores questions, embeddings, answers, and usage metadata. The knowledge base contains OS, Computer Architecture, and Computer Networks notes.

## Getting Started

Use Python 3.10+ (3.11 recommended).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

### Offline mode (default)

No API key or model download is required. Hash-based word vectors retrieve the best matching text chunk; no LLM generates the response.

### Live Gemini mode (optional)

```bash
python -m pip install -r requirements-live.txt
```

Create a `.env` file in the project root:

```dotenv
GOOGLE_API_KEY=your_api_key_here
GEMINI_MODEL=your_available_gemini_model_id
```

Select **Live Gemini** and click **Apply & reset**. Live mode uses Gemini embeddings (`gemini-embedding-001`) and a Gemini chat model to generate answers grounded in the retrieved context. API usage limits and charges may apply. Never commit your API key.

## Demo and Benchmark

1. Open the **Ask** tab and click **Deadlock** twice (miss, then exact hit).
2. Click **Similar question** to test semantic reuse (depends on the embedding and threshold).
3. Inspect unique cache entries and semantic matches in **Cache inspector**.
4. Run **Benchmark** to compare no cache, FIFO, LRU and LFU on the same 14-query sequence.

Example offline benchmark with L1 = 3, L2 = 8 and cache similarity threshold = 0.90: **64.3% cache hit rate**, reducing document-response operations from 14 to 5. This is a small offline workload, not a measured reduction in live LLM API usage. To observe policy differences under eviction pressure, set L1 = 2 and L2 = 3.

## Project Structure

```text
CacheRAG/
├── app.py                 # Streamlit interface
├── main.py                # Query orchestration and CLI
├── cache.py               # Cache hierarchy and eviction
├── rag.py                 # Embeddings, retrieval, generation
├── dashboard.py           # Statistics and settings
├── benchmark.py           # Policy comparison
├── documents/             # Technical knowledge base
├── requirements.txt
├── requirements-live.txt
└── README.md
```

## Limitations

The cache is in-memory and software-level, not a hardware CPU cache. Similarity does not guarantee equivalent answers; offline embeddings rely on word overlap. Reload the knowledge base after editing notes to invalidate stale cached answers. Exact hits avoid embeddings and generation; live semantic hits still require a query embedding API call.

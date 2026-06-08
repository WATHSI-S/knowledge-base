# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install in editable mode
pip install -e .

# Start dev server (auto-reload)
uvicorn app.main:app --reload

# Start on specific host/port
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Startup requires `.env` with `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` for non-OpenAI providers). See `.env.example`.

## Architecture

RAG pipeline: **Document → Chunker → Embedder → VectorStore + BM25 → HybridRetriever → Agent → Generator → SSE**

### Service initialization (lifespan in `app/main.py`)

All services are created once at startup and injected into route modules via `init_*_api()` functions. Routes store them as module-level globals.

- `EmbeddingService` is async (OpenAI client). A `SyncEmbedAdapter` wraps it for `ChunkingService` which needs synchronous embedding calls.
- `BM25Index` is rebuilt from ChromaDB on startup (`_rebuild_bm25_from_chroma`) — Chroma is the source of truth, BM25 is a performance index.
- `HybridRetriever` composes `VectorStore` + `BM25Index` + `EmbeddingService`.
- `AgenticRAG` wraps the retriever + generator with a LangGraph `StateGraph`.

### Agentic RAG flow (`app/services/agent.py`)

LangGraph `StateGraph` with nodes: `retrieve → decide → (rewrite → retrieve) → generate`. The `decide` node checks if top result score < `retrieval_threshold` (from config). If so, an LLM rewrites the query and retries (max `MAX_REWRITES=2`). If still below threshold after max rewrites, returns an error message.

### Hybrid retrieval (`app/services/retriever.py`)

Vector search (Chroma) and BM25 keyword search run in parallel. Results are merged with **Reciprocal Rank Fusion (RRF)**: `score = Σ 1/(k + rank)` across both result lists.

### Chunking strategies (`app/services/chunker.py`)

Three strategies exposed via `POST /api/compare/chunking`:
1. **Fixed-length** — `chunk_size=500, overlap=50` (character count)
2. **Semantic** — splits at sentence boundaries where adjacent sentence embeddings have low cosine similarity
3. **Recursive** — LangChain `RecursiveCharacterTextSplitter` with separators `\n\n → \n → 。→ .`

Semantic chunking requires an embedder implementing the `EmbedderProtocol` (sync `embed_texts` and `embed_query`).

### Document loading (`app/services/loader.py`)

Supports Markdown (native), PDF (`pypdf`), and URL (`httpx` + `BeautifulSoup`). Returns plain text + metadata. After loading, text is chunked → embedded → stored in both Chroma and BM25.

### API routes

| Route | Module |
|---|---|
| `POST /api/documents/upload` | `app/api/documents.py` |
| `POST /api/documents/import-url` | `app/api/documents.py` |
| `GET /api/documents` | `app/api/documents.py` |
| `DELETE /api/documents/{id}` | `app/api/documents.py` |
| `GET /api/documents/stats` | `app/api/documents.py` |
| `POST /api/chat` (SSE) | `app/api/chat.py` |
| `GET /api/chat/history/{id}` | `app/api/chat.py` |
| `POST /api/compare/chunking` | `app/api/compare.py` |

SSE chat response format: `data: {"type": "sources", "sources": [...]}`, `data: {"type": "token", "data": "..."}`, `data: {"type": "done"}`.

### Frontend

Single-page app at `/static/index.html` — Vanilla JS, no framework. Sidebar manages documents; main area is chat with SSE streaming. Compare function opens a modal dialog.

### Storage

- **ChromaDB** — `PersistentClient` at `./chroma_data/`. Stores chunks with embeddings + metadata.
- **BM25** — In-memory `BM25Okapi` from `rank_bm25`, tokenized with `jieba`. Rebuilt on startup and on every document mutation.
- **Conversation history** — In-memory dict in `AgenticRAG`, keyed by `conversation_id`.

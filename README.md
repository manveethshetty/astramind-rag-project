# AstraMind AI — RAG Research Console

A Retrieval-Augmented Generation (RAG) application that answers questions grounded in your own uploaded documents, with full citation transparency — every answer is backed by visible, scored evidence from the source material.

## 🌐 Live Demo

🚀 **Try AstraMind AI here:**

**Streamlit Cloud:**  

*(https://astramind.streamlit.app/)*


---

## Features

- **Multi-format document ingestion**: PDF, DOCX, TXT, Markdown
- **Hybrid retrieval**: combines semantic (embedding-based) search with BM25 keyword search, so both conceptual paraphrases and exact terms (acronyms, numbers, product names) are retrieved reliably
- **Conversational memory**: follow-up questions are automatically rewritten into standalone questions using recent chat history, so retrieval works correctly on ambiguous follow-ups like *"why is it useful?"*
- **Streaming responses**: answers render token-by-token as they're generated
- **Full citation transparency**: every answer is accompanied by an evidence panel showing the exact source file, page number, and similarity score for each retrieved chunk
- **Grounded generation**: the LLM is instructed to answer only from retrieved context, and to say so honestly when the knowledge base doesn't contain the answer, rather than hallucinating

---

## Architecture

```
┌─────────────┐    ┌───────────┐    ┌────────────┐    ┌────────────┐
│   loader.py  │ -> │splitter.py│ -> │embedder.py │ -> │ vectordb.py │
│ (PDF/DOCX/   │    │ (chunking │    │ (BGE-small │    │  (Chroma)   │
│  TXT/MD)     │    │ + overlap)│    │  embeddings)│    │  persistent │
└─────────────┘    └───────────┘    └────────────┘    └────────────┘
                                                              │
                                                       INGESTION ABOVE
                                                       QUERYING BELOW
                                                              │
┌─────────────┐    ┌───────────┐    ┌────────────┐    ┌────────────┐
│  memory.py   │ -> │ search.py │ -> │generator.py│ -> │  app.py     │
│ (query       │    │ (hybrid:  │    │ (Groq LLM, │    │ (Streamlit  │
│  condensing) │    │ semantic +│    │  streaming)│    │  UI)        │
│              │    │  BM25)    │    │            │    │             │
└─────────────┘    └───────────┘    └────────────┘    └────────────┘
```

All modules are orchestrated through `pipeline.py`, which exposes two entry points (`ingest_files`, `answer_query`) that `app.py` calls — the UI layer never talks to individual modules like `loader.py` or `vectordb.py` directly.

### Pipeline walkthrough

**Ingestion:**
1. `loader.py` extracts text from uploaded files, tagging every extracted piece with its source filename and page number (for PDFs; DOCX/TXT/MD are treated as single-page documents).
2. `splitter.py` splits text into ~500-token chunks with 50-token overlap, using a token-based sliding window (via `tiktoken`) rather than naive character splitting. Overlap prevents important sentences from being cut in half at chunk boundaries.
3. `embedder.py` converts each chunk into a 384-dimensional vector using `BAAI/bge-small-en-v1.5`.
4. `vectordb.py` stores the vectors, along with the original text and metadata (source, page), in a persistent ChromaDB collection.

**Querying:**
1. `memory.py` checks if there's prior conversation history. If so, it rewrites the user's raw question into a standalone question using an LLM call (query condensation) — this is what makes follow-up questions like "why is it useful?" retrieve correctly, since the raw phrase alone carries no searchable signal.
2. `search.py` runs the (possibly rewritten) question through both semantic search (Chroma) and keyword search (BM25) independently, normalizes both score sets to a 0–1 scale, and blends them with a configurable weight (`HYBRID_ALPHA`).
3. `generator.py` sends the top-ranked chunks + question to Groq's LLM (`openai/gpt-oss-120b`), with a system prompt that strictly constrains the answer to the retrieved context, and streams the response back token-by-token.
4. `app.py` renders the streaming answer alongside an evidence panel showing every retrieved chunk's source, page, and similarity score.

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| **Embedding model** | `BAAI/bge-small-en-v1.5` (local, via `sentence-transformers`) | Free, no rate limits, runs on CPU, strong retrieval quality-to-size ratio. Note: BGE models require an asymmetric embedding scheme — queries get a special instruction prefix, documents don't — implemented explicitly in `embedder.py`. |
| **Vector database** | ChromaDB (persistent, local) | Lightweight, embeds directly in the Python app, no separate server needed, good documentation. |
| **Keyword search** | BM25 (`rank_bm25`) | Complements semantic search on exact terms embeddings tend to under-weight (acronyms, numbers, specific names). |
| **LLM** | Groq (`openai/gpt-oss-120b`) | Very fast inference, generous free tier, native streaming support. |
| **Frontend** | Streamlit | Fast to build, good chat primitives (`st.chat_message`, `st.write_stream`, `st.status`), easy to theme with custom CSS. |

---

## Known Limitations

- **Scanned/image-only PDFs are not supported.** Text extraction requires a text layer; `pypdf` does not perform OCR. Pages with no extractable text are silently skipped (with a warning logged), rather than causing a crash.
- **BM25 index is rebuilt on every query** by pulling all chunks from Chroma. This is `O(n)` in total chunk count — fine at demo/bootcamp scale (hundreds of chunks), but would need caching + invalidation to scale to a much larger knowledge base.
- **No per-document deletion.** "Clear knowledge base" wipes everything; there's no way to remove a single document from an otherwise-populated knowledge base without rebuilding the index. Chroma supports metadata-filtered deletion, which would be the natural next step.
- **No reranking model.** Hybrid search blends semantic + keyword scores directly; a cross-encoder reranking step (e.g. Cohere Rerank or a local cross-encoder) would likely improve precision further but wasn't implemented in this version due to time constraints.
- **No authentication.** Any user with access to the deployed app can see and query the shared knowledge base; there's no per-user document isolation.

---

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd RAG-Pro

# 2. Create and activate a virtual environment (Python 3.11+ recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
# Create a .env file in the project root:
echo GROQ_API_KEY=your_key_here > .env
# (get a free key at console.groq.com)

# 5. Run the app
streamlit run app.py
```

---

## Project Structure

```
RAG-Pro/
├── app.py                  # Streamlit UI
├── requirements.txt
├── .env                    # Groq API key (not committed)
├── rag/
│   ├── config.py           # Centralized settings
│   ├── loader.py           # Multi-format document ingestion
│   ├── splitter.py         # Token-based chunking with overlap
│   ├── embedder.py         # BGE-small embeddings
│   ├── vectordb.py         # ChromaDB wrapper
│   ├── search.py           # Hybrid semantic + BM25 retrieval
│   ├── generator.py        # Groq LLM calls, streaming
│   ├── prompts.py          # System prompts (answer + query condensation)
│   ├── memory.py           # Conversation memory + query rewriting
│   ├── pipeline.py         # Orchestration layer
│   └── utils.py            # Logging
├── ui/
│   └── components.py       # Reusable Streamlit rendering (CSS, cards, header)
├── uploads/                # User-uploaded documents
└── chroma_db/              # Persistent vector store
```

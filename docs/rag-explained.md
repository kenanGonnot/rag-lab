# How the RAG works in `rag-lab`

A walkthrough of what Retrieval-Augmented Generation is, why it exists, and how **this specific repository** implements the "naive RAG" baseline end-to-end.

> Scope: this document covers the baseline pipeline that ships today (experiment 01). The roadmap in `README.md` lists the advanced techniques (hybrid retrieval, re-ranking, HyDE, RAGAS…) that will be layered on later — see [`rag-techniques-reference.md`](./rag-techniques-reference.md) for the conceptual notes on each.

---

## 1. What is RAG, in one paragraph?

A Large Language Model (LLM) only knows what it was trained on. Ask it about *your* PDF, *your* contract, *your* internal wiki, and it either refuses or hallucinates. **Retrieval-Augmented Generation** fixes that by bolting a search engine in front of the LLM: at question time we *retrieve* the most relevant pieces of your private corpus, paste them into the prompt as context, and ask the LLM to answer **using only that context**. The LLM stays frozen; the knowledge lives in an external index you control.

```
┌──────────┐   question    ┌──────────┐   top-k chunks   ┌──────────┐   grounded answer
│   User   │ ────────────▶ │ Retriever│ ───────────────▶ │   LLM    │ ────────────────▶
└──────────┘               └────┬─────┘                  └──────────┘
                                │
                                │ searches
                                ▼
                         ┌──────────────┐
                         │ Vector index │  ← built once from your docs
                         └──────────────┘
```

---

## 2. The two lifecycles: **build-time** vs **query-time**

This is the single most important mental model. A RAG system has two completely different flows that share only one artifact: **the index**.

```mermaid
flowchart TB
    subgraph BUILD["🛠️  BUILD-TIME  (offline, run once per corpus update)"]
        direction LR
        A[Raw docs<br/>PDF / TXT] --> B[DocumentLoader]
        B --> C[Chunker]
        C --> D[Embedder]
        D --> E[(FAISS index<br/>data/processed/<br/>faiss_index)]
    end

    subgraph QUERY["⚡  QUERY-TIME  (online, every user question)"]
        direction LR
        Q[User question] --> R[Retriever]
        R --> P[Prompt builder]
        P --> L[LLM<br/>gpt-4o]
        L --> ANS[Answer]
    end

    E -. loaded at startup .-> R

    style BUILD fill:#eef7ff,stroke:#4a90e2
    style QUERY fill:#fff6ec,stroke:#e2a14a
```

- **Build-time** happens in `experiments/01_naive_rag.ipynb`. It reads `data/raw/`, produces a FAISS index on disk, and then exits. You re-run it only when your documents change.
- **Query-time** happens in `chat/app.py`. It loads the existing index, spins up the NiceGUI chat on port 8080, and serves answers. **If the index is missing, the app refuses to start** — run the notebook first.

---

## 3. The four layers, mapped to the code

The repo is split into four packages. Each one owns one stage and exposes a small class. They are wired together in `chat/app.py::build_chain`.

```mermaid
flowchart LR
    subgraph ingestion["📥 ingestion/"]
        L[DocumentLoader<br/>loader.py]
        C[Chunker<br/>chunker.py]
        E[Embedder<br/>embedder.py]
    end
    subgraph retrieval["🔎 retrieval/"]
        V[VectorStore<br/>vector_store.py]
        RT[Retriever<br/>retriever.py]
    end
    subgraph generation["🤖 generation/"]
        PT[RAG_PROMPT<br/>prompt_templates.py]
        CH[RAGChain<br/>chain.py]
    end
    subgraph chat["💬 chat/"]
        APP[app.py<br/>entry point]
        UI[ChatUI<br/>ui.py]
    end
    CFG[config/settings.py<br/>Settings / get_settings] -.-> ingestion
    CFG -.-> retrieval
    CFG -.-> generation
    CFG -.-> chat

    L --> C --> E --> V
    V --> RT --> CH
    PT --> CH
    CH --> UI
    APP --> UI
```

Cross-cutting: **`config/settings.py`** is the only place env vars (`OPENAI_API_KEY`, models, chunk sizes, `top_k`) are read. Everyone else calls `get_settings()`.

---

## 4. Build-time, step by step

### 4.1 Load — `ingestion/loader.py`

`DocumentLoader` turns files on disk into a list of LangChain `Document` objects. Supported suffixes today: **`.pdf`** (via `PyPDFLoader`) and **`.txt`** (via `TextLoader`). It can load a single file or walk a directory (`load_directory`) — the notebook uses the directory mode on `data/raw/`.

### 4.2 Chunk — `ingestion/chunker.py`

Why chunk? Two reasons:
1. **Embedding models have context limits.** A 200-page PDF will not fit in one vector.
2. **Retrieval precision.** Smaller chunks → your top-k contains the exact passage that answers the question, not a whole chapter of noise.

`Chunker` supports two strategies, both from `langchain_text_splitters`:

| `strategy` | Splitter | Behaviour |
|---|---|---|
| `"fixed"` | `CharacterTextSplitter` | Hard split every `chunk_size` chars |
| `"recursive"` (default) | `RecursiveCharacterTextSplitter` | Tries `\n\n`, `\n`, `.`, ` ` in order — respects natural boundaries |

Defaults come from `Settings`: `chunk_size=512`, `chunk_overlap=50`. The overlap re-copies the tail of chunk N into the head of chunk N+1 so an answer that straddles a boundary is not lost.

### 4.3 Embed — `ingestion/embedder.py`

Each chunk is converted to a dense vector by OpenAI's `text-embedding-3-small` (default, configurable via `Settings.embedding_model`). Similar meanings → vectors close in cosine distance; that is what makes semantic search work.

`Embedder` is a thin wrapper around `OpenAIEmbeddings`. It exposes `embed_documents`, `embed_query`, and a `.client` property so the LangChain FAISS helper can plug straight in.

### 4.4 Index — `retrieval/vector_store.py`

`VectorStore` wraps **FAISS** (Facebook's in-memory vector index). Four methods:

- `build(documents)` — embed and index in one shot, via `FAISS.from_documents`.
- `save(path)` / `load(path)` — persist to / restore from `data/processed/faiss_index`.
- `as_retriever(top_k)` — hand LangChain a `BaseRetriever` bound to `k=top_k`.

At the end of the notebook, the index sits on disk. Build-time is done.

---

## 5. Query-time, step by step

Every turn of the chat runs this sequence, orchestrated by a single **LangChain LCEL** pipeline in `generation/chain.py`.

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as ChatUI (NiceGUI)
    participant CH as RAGChain (LCEL)
    participant R as Retriever (FAISS)
    participant P as RAG_PROMPT
    participant L as ChatOpenAI (gpt-4o)

    U->>UI: types question, presses Enter
    UI->>CH: await chain.arun(question)
    Note over CH: LCEL dict splits the input<br/>into two parallel branches
    CH->>R: retriever.invoke(question)
    R-->>CH: top-k Documents
    CH->>CH: _format_docs(docs)<br/>→ single context string
    CH->>P: fill {context, question}
    P-->>CH: ChatPromptValue
    CH->>L: invoke prompt
    L-->>CH: AIMessage
    CH->>CH: StrOutputParser → str
    CH-->>UI: answer text
    UI-->>U: renders chat bubble
```

### 5.1 The LCEL chain (the heart of it)

From `generation/chain.py`:

```python
self._chain = (
    {"context": retriever | _format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
```

Read it left-to-right as a pipe:

1. **Dict step** — splits one input (the question string) into a dict with two keys:
   - `context`: the question is piped into the `retriever`, which returns `Document`s; `_format_docs` joins their `page_content` with blank lines.
   - `question`: `RunnablePassthrough()` just copies the question through unchanged.
2. **`RAG_PROMPT`** — `ChatPromptTemplate` (see `generation/prompt_templates.py`) fills its `{context}` and `{question}` placeholders. The system instruction is:
   > *"Answer the question using only the provided context. If the answer is not contained in the context, say you don't know."*
   This is the anti-hallucination guardrail.
3. **`llm`** — `ChatOpenAI(model=settings.llm_model)` produces an `AIMessage`.
4. **`StrOutputParser()`** — unwraps it to a plain string for the UI.

### 5.2 The UI — `chat/ui.py`

`ChatUI` is a NiceGUI page on port 8080. On Enter it:
1. Appends the user message, re-renders history.
2. Shows a spinner, `await`s `chain.arun(question)` (async — the UI stays responsive).
3. Appends the answer, re-renders history.

Nothing fancy, and that is the point.

---

## 6. Configuration — the one source of truth

`config/settings.py` is a Pydantic `BaseSettings`. It loads `.env` once and exposes a typed object:

| Field | Default | Used by |
|---|---|---|
| `openai_api_key` | *(required)* | Embedder, ChatOpenAI |
| `embedding_model` | `text-embedding-3-small` | Embedder |
| `llm_model` | `gpt-4o` | RAGChain |
| `chunk_size` | `512` | Chunker |
| `chunk_overlap` | `50` | Chunker |
| `top_k` | `5` | `VectorStore.as_retriever` |

**Rule:** never read env vars elsewhere. Always call `get_settings()`.

---

## 7. Putting it all together — the full picture

```mermaid
flowchart TB
    classDef build fill:#eef7ff,stroke:#4a90e2,color:#000
    classDef query fill:#fff6ec,stroke:#e2a14a,color:#000
    classDef store fill:#f3e8ff,stroke:#8a4ae2,color:#000

    RAW[(data/raw/<br/>PDF • TXT)]:::build
    LOAD[DocumentLoader]:::build
    CHUNK[Chunker<br/>size=512, overlap=50]:::build
    EMB1[Embedder<br/>text-embedding-3-small]:::build
    IDX[(FAISS index<br/>data/processed/faiss_index)]:::store

    RAW --> LOAD --> CHUNK --> EMB1 --> IDX

    USER[User question]:::query
    EMB2[Same embedding model<br/>embed_query]:::query
    SEARCH[FAISS similarity search<br/>top_k=5]:::query
    DOCS[5 most similar chunks]:::query
    FMT[_format_docs<br/>join with blank lines]:::query
    PRMPT[RAG_PROMPT<br/>context + question]:::query
    LLM[ChatOpenAI gpt-4o]:::query
    PARSE[StrOutputParser]:::query
    OUT[Answer shown in NiceGUI]:::query

    USER --> EMB2 --> SEARCH
    IDX -. loaded at startup .-> SEARCH
    SEARCH --> DOCS --> FMT --> PRMPT --> LLM --> PARSE --> OUT
    USER -. passthrough .-> PRMPT
```

Key insight: **the same embedding model must be used at build-time and at query-time**. The question's vector only finds relevant chunks if it lives in the same vector space they were indexed in. That is why `Settings.embedding_model` is shared by `Embedder` (build) and by the embeddings object handed to `VectorStore.load` (query).

---

## 8. Strengths and limits of this baseline

### What works
- Small, readable, one-concept-per-file. Easy to swap any layer.
- Clear separation of build-time and query-time.
- The prompt explicitly asks the LLM to say "I don't know" when the context is insufficient — this kills a large class of hallucinations.
- LCEL makes the chain declarative: no imperative glue code, easy to replace `retriever` with something smarter later.

### What's naive (on purpose)
- **Chunking is blind.** A fixed character size can cut a table or a code block in half.
- **Retrieval is pure cosine similarity.** No keyword matching → rare terms and named entities (invoice numbers, proper nouns) can be missed. This is the motivation for [hybrid retrieval (§3 of the reference)](./rag-techniques-reference.md#3-hybrid-retrieval-bm25--vector).
- **No re-ranking.** The top-5 by bi-encoder similarity is not the top-5 by actual relevance. A cross-encoder re-rank fixes this at the cost of latency (§4 of the reference).
- **Single-shot retrieval.** Complex questions that need multi-hop reasoning will fetch one pool of chunks and hope for the best. Multi-query expansion and HyDE (§5–6) address this.
- **No evaluation.** We have no objective way to say "this change improved the system". That is what RAGAS (§8) is for.

Each of those limitations is an entry in the roadmap (`README.md`) and has its own experiment notebook slot.

---

## 9. Running it yourself

```bash
# 1. Configure
cp .env.example .env                      # then fill in OPENAI_API_KEY

# 2. Put some PDFs or TXT files into data/raw/

# 3. Build the index (build-time)
jupyter notebook experiments/01_naive_rag.ipynb   # run all cells

# 4. Start the chat (query-time)
python -m chat.app                        # → http://localhost:8080
```

If `python -m chat.app` raises a file-not-found on `data/processed/faiss_index`, you skipped step 3.

---

## 10. Glossary

- **Embedding** — a fixed-length vector (e.g. 1536 floats) that represents the meaning of a piece of text.
- **Vector store / index** — a data structure (FAISS here) that finds the nearest vectors to a query vector in sub-linear time.
- **Chunk** — a piece of a source document, small enough to embed meaningfully and retrieve precisely.
- **Top-k** — the *k* most similar chunks returned by the retriever for a given query. `k=5` here.
- **LCEL** — LangChain Expression Language, the `|`-piped composition used in `generation/chain.py`.
- **Grounding** — constraining the LLM to answer from the retrieved context rather than its parametric memory.

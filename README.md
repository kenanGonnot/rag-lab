# 🔍 rag-lab

A personal learning repository for exploring and implementing **Retrieval-Augmented Generation (RAG)** techniques — from naive RAG to advanced pipelines — with a simple chat interface.

---

## 🎯 Objectives

- Understand and implement the core components of a RAG pipeline
- Experiment with different retrieval strategies, chunking methods, and re-ranking techniques
- Build a functional chat interface to test RAG in a realistic setting
- Document findings and learnings along the way

---

## 🏗️ Project Structure

```
rag-lab/
├── data/                        # Raw documents used as knowledge base
│   ├── raw/                     # Original files (PDF, TXT, MD, etc.)
│   └── processed/               # Chunked & embedded documents
│
├── ingestion/                   # Document ingestion pipeline
│   ├── loader.py                # File loaders (PDF, TXT, CSV, Web)
│   ├── chunker.py               # Chunking strategies
│   └── embedder.py              # Embedding generation
│
├── retrieval/                   # Retrieval strategies
│   ├── vector_store.py          # Vector DB interface (FAISS / Chroma)
│   ├── retriever.py             # Base retriever
│   └── advanced/
│       ├── hybrid_retriever.py  # BM25 + vector hybrid
│       ├── reranker.py          # Cross-encoder re-ranking
│       └── multi_query.py       # Multi-query expansion
│
├── generation/                  # LLM generation
│   ├── prompt_templates.py      # Prompt templates
│   └── chain.py                 # RAG chain assembly
│
├── chat/                        # Chat interface
│   ├── app.py                   # Main app entry point
│   └── ui.py                    # NiceGUI / FastAPI UI
│
├── experiments/                 # Jupyter notebooks for exploration
│   ├── 01_naive_rag.ipynb
│   ├── 02_chunking_strategies.ipynb
│   ├── 03_hybrid_retrieval.ipynb
│   └── 04_reranking.ipynb
│
├── evaluation/                  # RAG evaluation
│   ├── ragas_eval.py            # RAGAS metrics
│   └── datasets/                # Eval Q&A datasets
│
├── config/
│   └── settings.py              # Centralized config (models, DB paths, etc.)
│
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🧪 Experiments Roadmap

| # | Experiment | Status |
|---|------------|--------|
| 01 | Naive RAG (load → chunk → embed → retrieve → generate) | 🔲 Todo |
| 02 | Chunking strategies (fixed, recursive, semantic) | 🔲 Todo |
| 03 | Hybrid retrieval (BM25 + vector) | 🔲 Todo |
| 04 | Re-ranking (cross-encoder) | 🔲 Todo |
| 05 | Multi-query expansion | 🔲 Todo |
| 06 | HyDE (Hypothetical Document Embeddings) | 🔲 Todo |
| 07 | Contextual compression | 🔲 Todo |
| 08 | RAG evaluation with RAGAS | 🔲 Todo |

---

## ⚙️ Tech Stack

| Layer | Tool |
|-------|------|
| LLM | OpenAI GPT-4o / Mistral |
| Embeddings | OpenAI `text-embedding-3-small` / `sentence-transformers` |
| Vector Store | FAISS (local) / ChromaDB |
| Framework | LangChain / LlamaIndex |
| UI | NiceGUI or FastAPI + HTML |
| Evaluation | RAGAS |
| Runtime | Python 3.11+ |
| Infra | Docker |

---

## 🚀 Quickstart

```bash
# Clone the repo
git clone https://github.com/kenanGonnot/rag-lab.git
cd rag-lab

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# → Add your OPENAI_API_KEY, MISTRAL_API_KEY, etc.

# Run the chat app
python chat/app.py
```

---

## 📚 Key Concepts Covered

- **Chunking**: Fixed-size, recursive, semantic, sentence-window
- **Embedding**: Dense vectors, sparse (BM25), late interaction (ColBERT)
- **Retrieval**: Top-k similarity, MMR, hybrid search
- **Generation**: Prompt engineering, context stuffing, compression
- **Evaluation**: Faithfulness, answer relevancy, context recall (RAGAS)

---

## 📝 Notes & Learnings

See [`experiments/`](./experiments/) for Jupyter notebooks with detailed observations per technique.

---

*Built by [Kenan Gonnot](https://kenan.gonnot.net) — for learning purposes.*
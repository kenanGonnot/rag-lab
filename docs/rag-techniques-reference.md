# 📖 RAG Techniques — Reference Sheet

Quick reference for all RAG techniques explored in this repo, with key concepts, trade-offs, and implementation notes.

---

## 1. Naive RAG (Baseline)

**Pipeline:** `Load → Chunk → Embed → Store → Retrieve → Generate`

### Steps
1. **Load** documents (PDF, TXT, web)
2. **Chunk** into fixed-size segments (e.g. 512 tokens, 50 overlap)
3. **Embed** each chunk with an embedding model
4. **Store** in a vector database (FAISS, Chroma)
5. **Retrieve** top-k chunks by cosine similarity
6. **Generate** answer with LLM + retrieved context

### Pros
- Simple to implement
- Good baseline to beat

### Cons
- Sensitive to chunk size
- No understanding of query intent
- Can retrieve irrelevant chunks

### Key parameters
- `chunk_size`: 256–1024 tokens
- `chunk_overlap`: 10–20% of chunk size
- `top_k`: 3–10 chunks

---

## 2. Chunking Strategies

| Strategy | Description | Best for |
|----------|-------------|----------|
| **Fixed-size** | Split every N tokens/chars | Simple docs, baseline |
| **Recursive** | Split by `\n\n`, `\n`, `.`, ` ` in order | General text |
| **Semantic** | Split on semantic similarity shifts | Long, varied docs |
| **Sentence-window** | Store sentence, retrieve ±N neighbors | Precision + context |
| **Document hierarchy** | Parent-child chunks (small retrieve, big context) | Large documents |

### Tips
- Start with `RecursiveCharacterTextSplitter` from LangChain
- Test different sizes on your specific corpus
- Overlap is critical — too little = broken context, too much = noise

---

## 3. Hybrid Retrieval (BM25 + Vector)

**Idea:** Combine sparse (keyword) and dense (semantic) retrieval.

```
Query
  ├── BM25 retriever → top-k sparse results
  ├── Vector retriever → top-k dense results
  └── RRF fusion → merged ranked list
```

- **BM25**: Great for exact keyword matches, rare terms, named entities
- **Vector**: Great for semantic similarity, paraphrases
- **RRF (Reciprocal Rank Fusion)**: Simple score fusion, no need to normalize

### When to use
- Technical docs with specific jargon
- Mixed corpora (factual + descriptive)

---

## 4. Re-Ranking

**Idea:** Use a cross-encoder to re-score the top-k retrieved chunks.

```
Retrieve top-20 → Re-rank with cross-encoder → Take top-3 → Generate
```

- **Bi-encoder** (used in retrieval): Fast, approximate
- **Cross-encoder** (used in re-ranking): Slow, precise — looks at query + chunk together

### Models
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (lightweight)
- Cohere Rerank API (managed)

### Trade-off
- Adds latency but improves relevance significantly
- Only re-rank top 20–50, not the entire corpus

---

## 5. Multi-Query Expansion

**Idea:** Generate N variations of the user query, retrieve for each, then deduplicate.

```
User query → LLM generates 3-5 reformulations
Each reformulation → retrieval
Union of results → deduplication → re-rank → generate
```

### Why it works
- Overcomes the "vocabulary mismatch" problem
- Captures multiple angles of a complex question

### LangChain tool
`MultiQueryRetriever`

---

## 6. HyDE (Hypothetical Document Embeddings)

**Idea:** Generate a hypothetical answer to the query, then use its embedding to retrieve real documents.

```
Query → LLM generates fake answer → Embed fake answer → Retrieve real docs by similarity
```

### Why it works
- Query and document embeddings live in different semantic spaces
- A hypothetical doc is closer to real docs than the raw query

### Risk
- If the LLM hallucinates in the fake answer, retrieval can go off-track

---

## 7. Contextual Compression

**Idea:** After retrieval, extract only the relevant portions of each chunk.

```
Retrieved chunks → LLM or extractor → Compressed, relevant snippets → Generate
```

### Implementations
- `LLMChainExtractor`: Use LLM to compress
- `EmbeddingsFilter`: Keep only sentences above similarity threshold

### When to use
- Chunks are long and contain irrelevant content
- Context window is limited

---

## 8. RAG Evaluation with RAGAS

**Key metrics:**

| Metric | What it measures |
|--------|-----------------|
| **Faithfulness** | Is the answer grounded in the retrieved context? |
| **Answer Relevancy** | Is the answer relevant to the question? |
| **Context Recall** | Does the context contain the necessary information? |
| **Context Precision** | Is the retrieved context precise (low noise)? |

### Setup
```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall

results = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_recall]
)
```

### Dataset format
```python
{
    "question": "...",
    "answer": "...",            # LLM output
    "contexts": ["...", "..."], # Retrieved chunks
    "ground_truth": "..."       # Reference answer
}
```

---

## 🔗 Useful Resources

- [LangChain RAG docs](https://python.langchain.com/docs/use_cases/question_answering/)
- [LlamaIndex RAG guide](https://docs.llamaindex.ai/en/stable/)
- [RAGAS](https://docs.ragas.io/)
- [RAG Survey Paper (2312.10997)](https://arxiv.org/abs/2312.10997)
- [Advanced RAG techniques — illustrated overview](https://towardsdatascience.com/advanced-rag-techniques-an-illustrated-overview-04d193d8fec6)
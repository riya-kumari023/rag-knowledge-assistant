# RAG Knowledge Assistant

Ask questions about your own documents and get answers backed by the passages they came from,
running entirely on a laptop CPU with open models.

The project is built in stages. **Stage 1, retrieval, is done**: finding the right passages for
a question, measured on a public benchmark. Answer generation comes next (see [Roadmap](#roadmap)).

## Results: stage 1, retrieval

Benchmark: [BEIR](https://github.com/beir-cellar/beir) SciFact, test split. 300 scientific
claims are searched against 5,183 paper abstracts, with relevance judged by experts. Everything
runs on a laptop CPU (12 threads, no GPU).

| Setup | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (keyword) | 0.684 | 0.811 | 0.649 | 0.913 | 1 ms | 2 ms |
| Dense (bge-small-en-v1.5) | 0.725 | 0.844 | 0.691 | 0.952 | 42 ms | 77 ms |
| **Hybrid (BM25 + dense, RRF)** | **0.734** | **0.855** | **0.701** | **0.965** | 46 ms | 90 ms |
| Hybrid + cross-encoder rerank | 0.702 | 0.832 | 0.669 | 0.965 | 1,250 ms | 1,478 ms |

Full output with every setting: [results/retrieval-scifact.json](results/retrieval-scifact.json).
Reproduce with `rag-assistant eval-retrieval`.

**What the numbers show**

- **Hybrid search is the best setup.** It scores 5.0 points of nDCG@10 above BM25 and 0.9 above
  dense search alone, for 4 ms more per query. It also finds 96.5% of the relevant abstracts in
  its top 100, against 91.3% for BM25. That matters for the next stage, because an answer can
  only use passages that retrieval found.
- **Reranking made results worse here, and 27 times slower.** The cross-encoder
  (ms-marco-MiniLM-L-6-v2) was trained on web search queries, and SciFact's queries are
  scientific claims. Reordered by it, hybrid search's top 30 drop from 0.734 to 0.702. That is
  close to the 0.688 the BEIR paper reports for a MiniLM cross-encoder over BM25: on this data,
  the reranker ranks less well than the embedding model it was meant to improve on. Reranking
  stays available as an option, but should be measured on a document set before it is enabled.
- **Sanity check against published numbers.** BM25 here scores 0.684, against 0.665 for BM25
  in the BEIR paper (Thakur et al., 2021, Table 2). Being this close is evidence that the data
  loading and metric code are right. The small gain probably comes from stemming and from
  indexing titles.

**Next experiments**

- A reranker trained on broader data (such as bge-reranker-base), and how many results to rerank.
- Chunk size: at 250 words, 22% of SciFact abstracts are split into two or more chunks.
  Compare 150, 250 and 400.
- A larger embedding model (bge-base-en-v1.5), to see how much quality its extra latency buys.

## How it works

```mermaid
flowchart LR
    F["Files<br/>.txt .md .pdf"] --> C["Chunker<br/>sentence-aware<br/>250 words, 50 overlap"]
    C --> E["Embedder<br/>bge-small-en-v1.5 (ONNX)"]
    C --> B["BM25 index<br/>stop words + stemming"]
    E --> Q[("Qdrant")]
    U["Question"] --> DS["Dense search"]
    U --> KS["Keyword search"]
    Q --> DS
    B --> KS
    DS --> R["Reciprocal rank fusion"]
    KS --> R
    R --> X["Cross-encoder reranker<br/>(optional)"]
    X --> O["Top passages<br/>with sources"]
```

1. **Chunking.** Documents are split into chunks of up to 250 words along sentence boundaries.
   Each chunk repeats the last ~50 words of the one before it, so a fact that straddles a
   boundary still appears whole somewhere. The document title is indexed with every chunk.
2. **Two indexes from the same chunks.** Dense vectors (BAAI/bge-small-en-v1.5, 384 dimensions)
   go into Qdrant; a BM25 index (bm25s, English stop words removed, Snowball stemming) is
   stored next to it.
3. **Hybrid search.** A question runs through both indexes (100 results each), and the two
   ranked lists are merged with reciprocal rank fusion.
4. **Reranking (optional).** A cross-encoder reads the question together with each of the top
   30 passages and reorders them.

### Design decisions

- **Hybrid instead of dense only.** Keyword search finds exact terms, such as gene names,
  acronyms and part numbers, which embeddings tend to blur. Embeddings find paraphrases that
  share no words with the question. Fusing the two covers both failure modes.
- **Reciprocal rank fusion instead of adding scores.** BM25 scores and cosine similarities sit
  on different, query-dependent scales. RRF uses only ranks, so it needs no tuning to combine
  them.
- **fastembed (ONNX Runtime) instead of PyTorch.** The models run on CPU with a small install
  (no multi-gigabyte PyTorch download), so the project runs on any laptop.
- **Qdrant in embedded mode.** No server is needed to try the project. Setting `QDRANT_URL`
  points the same code at a Qdrant server.
- **Evaluation at document level.** BEIR judges whole documents, so the evaluation keeps the
  best-ranked chunk of each document before scoring.

## Quick start

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Index and search your own documents (.txt, .md, .pdf)
rag-assistant ingest path/to/your/docs
rag-assistant search "how are lightning strikes located?"
rag-assistant search "how are lightning strikes located?" --rerank -k 3

# Reproduce the benchmark
rag-assistant download scifact
rag-assistant eval-retrieval      # writes results/retrieval-scifact.json and .md

# Tests (no model downloads, no network)
pytest
```

Models download on first use into `storage/models` (about 150 MB for both). Built indexes go to `storage/`, datasets to `data/`; both are ignored by git.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `RAG_DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | embedding model (any fastembed text model) |
| `RAG_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | cross-encoder for `--rerank` |
| `RAG_CHUNK_WORDS` | `250` | maximum words per chunk |
| `RAG_OVERLAP_WORDS` | `50` | words repeated from the previous chunk |
| `RAG_INDEX_DIR` | `storage/index` | where `ingest` writes the index |
| `RAG_MODEL_CACHE` | `storage/models` | where models are downloaded |
| `QDRANT_URL` | (empty) | a Qdrant server to use instead of embedded mode |

## Project layout

```
src/rag_assistant/
  documents.py        Document and Chunk types; loaders for .txt, .md, .pdf
  chunking.py         sentence-aware chunking with overlap
  embeddings.py       dense embedder (fastembed) and a hashing embedder for tests
  lexical.py          BM25 index with stemming, saved to disk
  index.py            builds and queries Qdrant and BM25 together
  retriever.py        bm25 / dense / hybrid search, RRF, reranking
  rerank.py           cross-encoder reranker
  evaluation/         BEIR loading, nDCG / recall / MRR, the evaluation runner
  cli.py              the rag-assistant command
tests/                unit and end-to-end tests (31)
results/              benchmark outputs, committed
```

## Roadmap

- [x] **Stage 1: retrieval.** BM25, dense and hybrid search with reranking; benchmark on BEIR
      SciFact; tests and CI.
- [ ] **Stage 2: answers.** Answers with inline citations from a local LLM (Ollama); a FastAPI
      service; `docker compose up` with a Qdrant server.
- [ ] **Stage 3: answer quality.** A hand-checked question set; faithfulness and answer
      relevance scores; a public demo.

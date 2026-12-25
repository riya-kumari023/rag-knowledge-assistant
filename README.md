# RAG Knowledge Assistant

Ask questions about your own documents and get answers that cite the passages they came from.
Retrieval is hybrid (keyword + embeddings) and measured on a public benchmark; answers come
from any open model, from Ollama on a laptop to a free hosted API. The whole service runs on a
CPU in about 340 MB of memory, small enough for a free hosting tier.

**Live demo: <https://rag-knowledge-assistant-lj94.onrender.com>** (free plan: the first visit
after a quiet spell takes about a minute while the service wakes up).

- **Cited answers.** Every sentence cites the numbered passages behind it, like `[1][3]`. The
  service checks the citations, flags answers that cite nothing, and shows the passages next to
  the answer.
- **Hybrid retrieval, measured.** BM25 and dense search fused with reciprocal rank fusion:
  nDCG@10 0.734 on BEIR SciFact, 5.0 points above BM25 alone ([results](#results-retrieval)).
- **Works without a language model.** With no model configured, or when the model is down or
  out of quota, answers are extracted from the best-matching passage sentences instead.
- **A web page made for checking answers.** Hover a citation to read its passage; the
  question's words are marked in every passage; passages the answer did not cite fold away.
  Answers stream in with live progress and can be copied, shared as a link, asked again and
  rated. Light and dark themes, keyboard shortcuts, and no build step or CDN.
- **Production service.** FastAPI with streaming answers, a web page, rate limits, an admin
  token for document changes, security headers, request ids, JSON logs, Prometheus metrics,
  health checks, an answer cache, a non-root Docker image with the model and index baked in,
  and CI that smoke-tests the container.

![The web page: an answer from Gemma 4 with checked citations, one citation's passage
previewed, and the cited sources below with the question's words marked](docs/screenshot.png)

## Results: retrieval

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
  its top 100, against 91.3% for BM25. That matters for answers, because an answer can only use
  passages that retrieval found.
- **Reranking made results worse here, and 27 times slower.** The cross-encoder
  (ms-marco-MiniLM-L-6-v2) was trained on web search queries, and SciFact's queries are
  scientific claims. Reordered by it, hybrid search's top 30 drop from 0.734 to 0.702. That is
  close to the 0.688 the BEIR paper reports for a MiniLM cross-encoder over BM25: on this data,
  the reranker ranks less well than the embedding model it was meant to improve on. Reranking
  stays available as an option (off by default in the web service), but should be measured on
  a document set before it is enabled.
- **Sanity check against published numbers.** BM25 here scores 0.684, against 0.665 for BM25
  in the BEIR paper (Thakur et al., 2021, Table 2). Being this close is evidence that the data
  loading and metric code are right. The small gain probably comes from stemming and from
  indexing titles.
- **The embedded vector store changed nothing but speed.** Version 0.2 replaced embedded Qdrant
  with an exact numpy search (see [design decisions](#design-decisions)). Re-running the
  benchmark gave the same scores to four decimals, and hybrid search got faster: 35 ms p50 and
  61 ms p95. The table keeps the original run.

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
    E --> V[("Vector store<br/>numpy, or Qdrant")]
    U["Question"] --> DS["Dense search"]
    U --> KS["Keyword search"]
    V --> DS
    B --> KS
    DS --> R["Reciprocal rank fusion"]
    KS --> R
    R --> P["Top 5 passages,<br/>numbered [1]..[5]"]
    P --> L["Open LLM<br/>Ollama, Groq, vLLM, ..."]
    L --> A["Answer citing [n]<br/>citations checked"]
    P -.->|no LLM, or it fails| X["Extractive answer"]
```

1. **Chunking.** Documents are split into chunks of up to 250 words along sentence boundaries.
   Each chunk repeats the last ~50 words of the one before it, so a fact that straddles a
   boundary still appears whole somewhere. The document title is indexed with every chunk.
2. **Two indexes from the same chunks.** Dense vectors (BAAI/bge-small-en-v1.5, 384 dimensions)
   go into the vector store with the chunks; a BM25 index (bm25s, English stop words removed,
   Snowball stemming) is built from the same chunks.
3. **Hybrid search.** A question runs through both indexes (100 results each), and the two
   ranked lists are merged with reciprocal rank fusion.
4. **Answering.** The top 5 passages are numbered and sent to the language model with
   instructions to answer only from them, cite each sentence by number, and say so when the
   passages don't answer the question. The answer streams back token by token.
5. **Checking.** Citations are parsed from the answer and matched to the passages. Citations to
   passages that weren't provided are reported, and an answer that cites nothing is flagged so
   the reader knows to check it.

### Design decisions

- **Hybrid instead of dense only.** Keyword search finds exact terms, such as gene names,
  acronyms and part numbers, which embeddings tend to blur. Embeddings find paraphrases that
  share no words with the question. Fusing the two covers both failure modes.
- **Reciprocal rank fusion instead of adding scores.** BM25 scores and cosine similarities sit
  on different, query-dependent scales. RRF uses only ranks, so it needs no tuning to combine
  them.
- **Numbered passages and checked citations.** Asking for `[n]` markers makes each claim
  traceable, and checking them in code (rather than trusting the model) catches citations of
  passages that don't exist and answers that cite nothing.
- **One client for every model.** Ollama, llama.cpp, vLLM, LM Studio, Groq, Cerebras and
  OpenRouter all serve the OpenAI-compatible chat API, so one small streaming client (httpx,
  no vendor SDK) covers local and hosted open models. Reasoning sections that models write into
  the answer (`<think>` from Qwen 3 and DeepSeek R1, `<thought>` from Gemma 4) are stripped
  from the stream.
- **Degrade instead of failing.** If the model is unreachable, rate-limited, out of quota or
  too slow to start (free tiers sometimes queue a request for over a minute), the service
  retries within a time budget, then answers extractively from the same passages and says so.
  Free API tiers run out; the demo keeps working.
- **Cache finished answers.** Visitors of a demo ask the same questions again, starting with
  the example questions. Complete model answers are kept in memory for an hour (keyed by the
  normalised question, the search settings and the index version), so repeats are instant and
  cost no LLM quota. Fallback and cut-off answers are not cached, and uploads or deletes empty
  the cache.
- **An embedded numpy vector store instead of embedded Qdrant.** Embedded Qdrant searches by
  brute force anyway, but importing and opening it cost about 230 MB of memory. A float32
  matrix and one matrix-vector product give the same exact results (verified on the
  benchmark) in about a millisecond and a few tens of MB, which is what lets the service fit in
  a 512 MB free instance. For corpora too large for memory, `QDRANT_URL` points the same code at
  a Qdrant server (`pip install '.[qdrant]'`). The vector store holds the chunks, so the BM25
  index is rebuilt from it at startup if it is missing.
- **fastembed (ONNX Runtime) instead of PyTorch.** The models run on CPU with a small install
  (no multi-gigabyte PyTorch download), so the project runs on any laptop.
- **Evaluation at document level.** BEIR judges whole documents, so the evaluation keeps the
  best-ranked chunk of each document before scoring.

## Quick start

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Index your own documents (.txt, .md, .pdf), or a BEIR dataset
rag-assistant ingest path/to/your/docs
rag-assistant download scifact && rag-assistant ingest data/scifact --beir

# Search, and ask (answers are extractive until a language model is configured)
rag-assistant search "how are lightning strikes located?"
rag-assistant ask "how are lightning strikes located?"

# Answers from an open model running locally with Ollama (https://ollama.com)
ollama pull qwen2.5:3b
export RAG_LLM_BASE_URL=http://localhost:11434/v1 RAG_LLM_MODEL=qwen2.5:3b
rag-assistant ask "how are lightning strikes located?"

# The web app and API, at http://127.0.0.1:8000 (API docs at /docs)
rag-assistant serve

# Reproduce the benchmark, and run the tests (no model downloads, no network)
rag-assistant eval-retrieval
pytest
```

Models download on first use into `storage/models` (about 70 MB for the embedding model).
Built indexes go to `storage/`, datasets to `data/`; both are ignored by git.

### With Docker

```bash
docker build -t rag-assistant .          # bakes in the model and the SciFact demo index
docker run -p 8000:8000 rag-assistant    # extractive answers; add -e RAG_LLM_... for an LLM

docker compose up -d --build             # the app plus Ollama
docker compose exec ollama ollama pull qwen2.5:3b
```

## HTTP API

Interactive documentation is served at `/docs`.

| Method and path | What it does |
|---|---|
| `POST /api/ask` | Answer a question with citations. `{"question": "...", "stream": true}` streams server-sent events: `sources`, then `token`s, then `done` with the checked answer (`cached` says whether it came from the answer cache). |
| `POST /api/feedback` | Rate an answer: `{"question": "...", "vote": "up"}` or `"down"`. Counted in `/metrics` and logged with the question. |
| `POST /api/search` | The best-matching passages for a query (`k`, `mode`: hybrid, dense or bm25). |
| `GET /api/documents` | List indexed documents (`q`, `offset`, `limit`). |
| `POST /api/documents` | Upload .txt, .md or .pdf files and index them. Needs `Authorization: Bearer <RAG_ADMIN_TOKEN>`. |
| `DELETE /api/documents/{id}` | Remove a document. Needs the admin token. |
| `GET /api/info` | Index size, model, limits. |
| `GET /healthz`, `GET /readyz` | Liveness, and readiness (503 while the index is empty). |
| `GET /metrics` | Prometheus metrics: requests, latency, answers by method, cache hits, ratings, rate limiting. |

```bash
curl -s localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "Does vitamin D deficiency raise the risk of multiple sclerosis?"}'
```

Questions are capped at 1,000 characters and request bodies at 64 KB. Requests are rate
limited per client and in total (429 with `Retry-After`). Uploading or deleting documents is
disabled unless `RAG_ADMIN_TOKEN` is set.

## Deploy for free

The repository deploys as is to [Render](https://render.com)'s free plan, with answers from
Gemma 4, Google's open-weight model, on the free tier of the
[Gemini API](https://aistudio.google.com):

1. Create a free Gemini API key at <https://aistudio.google.com/apikey> (optional: without it,
   answers are extractive).
2. In Render, choose **New > Blueprint** and pick this repository. [render.yaml](render.yaml)
   defines the service; Render asks for `RAG_LLM_API_KEY` (spaces or a newline pasted around
   the key are ignored).
3. Render builds the image (the SciFact index is built during the build, about 10 minutes the
   first time) and serves it at `https://<name>.onrender.com`. Later pushes deploy after CI
   passes.

What to expect from free plans: the service sleeps after 15 minutes without traffic and takes
about a minute to wake; its disk is not persistent, so uploaded documents disappear on restart
(the demo index is in the image). The Gemini API free tier has per-minute and daily request
limits; when they run out, answers fall back to extraction until the quota resets. Any other
OpenAI-compatible provider, such as Groq, works by changing `RAG_LLM_BASE_URL`,
`RAG_LLM_MODEL`, `RAG_LLM_EXTRA` and `RAG_LLM_API_KEY` ([.env.example](.env.example) has
examples).

The same image runs anywhere Docker does (a VPS, Cloud Run, Fly.io, a Hugging Face Docker
Space); it listens on `$PORT`.

## Settings

All settings are environment variables; [.env.example](.env.example) lists every one.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LLM_BASE_URL` | (empty) | OpenAI-compatible API for answers; empty means extractive answers |
| `RAG_LLM_MODEL` | (empty) | model name, e.g. `qwen2.5:3b` (Ollama), `gemma-4-26b-a4b-it` (Gemini API) |
| `RAG_LLM_API_KEY` | (empty) | API key, if the provider needs one |
| `RAG_LLM_EXTRA` | `{}` | extra request fields as JSON, e.g. `{"reasoning_effort": "low"}` |
| `RAG_LLM_MAX_RETRIES` | `2` | retries after a rate limit, server error or failed connection |
| `RAG_LLM_START_TIMEOUT` | `0` | seconds, across retries, for the model to start answering before falling back to extraction (`0`: no limit) |
| `RAG_ANSWER_PASSAGES` | `5` | passages an answer is written from |
| `RAG_ANSWER_CACHE_SIZE` | `256` | finished answers kept in memory (`0` turns the cache off) |
| `RAG_ANSWER_CACHE_TTL` | `3600` | seconds a cached answer is kept |
| `RAG_ADMIN_TOKEN` | (empty) | enables uploading and deleting documents |
| `RAG_RATE_LIMIT` | `20` | requests a minute per client (`0` turns limiting off) |
| `RAG_GLOBAL_RATE_LIMIT` | `120` | requests a minute for all clients together |
| `RAG_CLIENT_IP_HEADER` | (empty) | trusted header(s) with the client address, e.g. `CF-Connecting-IP` |
| `RAG_DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | embedding model (any fastembed text model) |
| `RAG_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | cross-encoder for `--rerank` |
| `RAG_ALLOW_RERANK` | `false` | allow reranking through the API |
| `RAG_CHUNK_WORDS` | `250` | maximum words per chunk |
| `RAG_OVERLAP_WORDS` | `50` | words repeated from the previous chunk |
| `RAG_INDEX_DIR` | `storage/index` | where the index lives |
| `RAG_MODEL_CACHE` | `storage/models` | where models are downloaded |
| `RAG_EMBED_THREADS` | (auto) | ONNX Runtime threads; `1` on small instances |
| `QDRANT_URL` | (empty) | a Qdrant server instead of the embedded vector store |
| `RAG_LOG_FORMAT` | `text` | `json` for one JSON object per log line |

## Project layout

```
src/rag_assistant/
  documents.py        Document and Chunk types; loaders for .txt, .md, .pdf
  chunking.py         sentence-aware chunking with overlap
  embeddings.py       dense embedder (fastembed) and a hashing embedder for tests
  lexical.py          BM25 index with stemming, saved to disk
  vectors.py          embedded numpy vector store, and a Qdrant server store
  index.py            builds and queries the vector store and BM25 together
  retriever.py        bm25 / dense / hybrid search, RRF, reranking
  rerank.py           cross-encoder reranker
  llm.py              streaming client for OpenAI-compatible chat APIs
  answer.py           prompt, citation checking, extractive fallback, answer stream
  cache.py            in-memory cache of finished answers
  service.py          the knowledge base behind the API: locking, uploads, deletes
  api.py              FastAPI app: endpoints, rate limits, security headers, metrics
  web/                the web page (plain HTML, CSS and JavaScript; no build step)
  evaluation/         BEIR loading, nDCG / recall / MRR, the evaluation runner
  cli.py              the rag-assistant command
scripts/              demo index build (used by the Dockerfile), dependency lock
tests/                unit, API and end-to-end tests (no network)
results/              benchmark outputs, committed
```

## Roadmap

- [x] **Stage 1: retrieval.** BM25, dense and hybrid search with reranking; benchmark on BEIR
      SciFact; tests and CI.
- [x] **Stage 2: answers.** Streaming answers with checked inline citations from open models
      (Ollama locally, any OpenAI-compatible API); extractive fallback; FastAPI service and web
      page; Docker image and `docker compose` with Ollama; free deployment on Render.
- [ ] **Stage 3: answer quality.** A hand-checked question set; faithfulness and answer
      relevance scores; comparing models and passage counts.

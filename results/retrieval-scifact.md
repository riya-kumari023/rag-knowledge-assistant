# Retrieval on BEIR scifact (test, 300 queries)

| Run | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.684 | 0.811 | 0.649 | 0.913 | 1 | 2 |
| dense | 0.725 | 0.844 | 0.691 | 0.952 | 42 | 77 |
| hybrid | 0.734 | 0.855 | 0.701 | 0.965 | 46 | 90 |
| hybrid+rerank | 0.702 | 0.832 | 0.669 | 0.965 | 1250 | 1478 |

Dense model: BAAI/bge-small-en-v1.5 · reranker: Xenova/ms-marco-MiniLM-L-6-v2 · 6430 chunks of up to 250 words (50 overlap) · 12 CPU threads, no GPU

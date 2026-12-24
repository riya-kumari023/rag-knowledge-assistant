"""Download the embedding model and build the demo index that the Docker image ships with.

Runs during `docker build` (see the Dockerfile), so a container starts with everything it needs
and downloads nothing. It imports only the modules that indexing needs, so the Docker layer it
produces stays cached when the web app, API or command line change.

    python scripts/build_demo_index.py --corpus scifact   # a BEIR dataset name
    python scripts/build_demo_index.py --corpus none      # only fetch the model
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rag_assistant.chunking import chunk_documents
from rag_assistant.config import Settings
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.evaluation import beir
from rag_assistant.index import HybridIndex


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="scifact", help='a BEIR dataset name, or "none"')
    parser.add_argument("--data", type=Path, default=Path("/tmp/beir"))
    args = parser.parse_args()

    settings = Settings()
    start = time.perf_counter()
    embedder = FastEmbedEmbedder(settings.dense_model, settings.model_cache_dir)
    print(f"model {embedder.name} ready in {time.perf_counter() - start:.0f}s", flush=True)
    if args.corpus == "none":
        print("no demo corpus: the index starts empty")
        return 0

    path = beir.download(args.corpus, args.data)
    docs = beir.load_corpus(path)
    chunks = chunk_documents(docs, settings.chunk_words, settings.overlap_words)
    print(f"indexing {len(docs)} documents as {len(chunks)} chunks", flush=True)

    def progress(done: int, total: int) -> None:
        if done == total or done % 1024 == 0:
            print(f"  embedded {done}/{total}", flush=True)

    index = HybridIndex(settings.index_dir, embedder)
    try:
        meta = index.build(
            chunks,
            progress=progress,
            extra_meta={
                "source": f"BEIR {args.corpus}",
                "chunk_words": settings.chunk_words,
                "overlap_words": settings.overlap_words,
            },
        )
    finally:
        index.close()
    print(f"index ready: {meta['documents']} documents, {meta['chunks']} chunks", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

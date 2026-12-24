"""Command line: ingest documents, search them, and measure retrieval quality."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .chunking import chunk_documents
from .config import Settings


def _progress(label: str):
    def report(done: int, total: int) -> None:
        print(f"\r{label}: {done}/{total}", end="", file=sys.stderr, flush=True)
        if done >= total:
            print(file=sys.stderr)

    return report


def _embedder(settings: Settings, model: str | None = None):
    from .embeddings import FastEmbedEmbedder

    return FastEmbedEmbedder(model or settings.dense_model, settings.model_cache_dir)


def _reranker(settings: Settings):
    from .rerank import CrossEncoderReranker

    return CrossEncoderReranker(settings.rerank_model, settings.model_cache_dir)


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    from .documents import load_directory
    from .index import HybridIndex

    docs = load_directory(args.path)
    if not docs:
        print(f"No .txt, .md or .pdf files with text found in {args.path}", file=sys.stderr)
        return 1
    chunks = chunk_documents(docs, settings.chunk_words, settings.overlap_words)
    index = HybridIndex(args.index_dir, _embedder(settings), qdrant_url=settings.qdrant_url)
    try:
        meta = index.build(
            chunks,
            progress=_progress("Embedding chunks"),
            extra_meta={
                "source": str(Path(args.path).resolve()),
                "chunk_words": settings.chunk_words,
                "overlap_words": settings.overlap_words,
            },
        )
    finally:
        index.close()
    print(
        f"Indexed {meta['documents']} documents as {meta['chunks']} chunks "
        f"in {meta['build_seconds']}s, into {args.index_dir}"
    )
    return 0


def cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    from .index import HybridIndex, read_meta
    from .retriever import Retriever

    meta = read_meta(args.index_dir)
    if not meta:
        print(
            f"No index in {args.index_dir}; run `rag-assistant ingest PATH` first", file=sys.stderr
        )
        return 1
    index = HybridIndex(
        args.index_dir,
        _embedder(settings, meta["dense_model"]),
        collection=meta["collection"],
        qdrant_url=settings.qdrant_url,
    )
    try:
        retriever = Retriever(index, _reranker(settings) if args.rerank else None)
        hits = retriever.search(args.query, k=args.k, mode=args.mode, rerank=args.rerank)
    finally:
        index.close()

    if args.json:
        print(json.dumps([{"score": h.score, **vars(h.chunk)} for h in hits], indent=2))
        return 0
    if not hits:
        print("No results.")
    for rank, hit in enumerate(hits, start=1):
        print(
            f"[{rank}] {hit.score:.4f}  {hit.chunk.source or hit.chunk.doc_id}  "
            f"(chunk {hit.chunk.position})"
        )
        print(textwrap.indent(textwrap.fill(textwrap.shorten(hit.chunk.text, 400), 96), "    "))
        print()
    return 0


def cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluation import beir

    path = beir.download(args.name, args.dest)
    print(f"{args.name} is in {path}")
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluation import beir
    from .evaluation.retrieval import Run, evaluate, markdown_table
    from .index import HybridIndex, read_meta
    from .retriever import Retriever

    runs = [Run.parse(r) for r in args.runs.split(",")]
    dataset = beir.load(args.dataset, split=args.split)
    index_dir = args.index_dir or Path("storage/eval") / dataset.name
    wanted = {
        "dataset": dataset.name,
        "dense_model": settings.dense_model,
        "chunk_words": settings.chunk_words,
        "overlap_words": settings.overlap_words,
        "documents": len(dataset.corpus),
    }
    index = HybridIndex(
        index_dir,
        _embedder(settings),
        collection=f"beir-{dataset.name}",
        qdrant_url=settings.qdrant_url,
    )
    try:
        meta = read_meta(index_dir)
        if args.rebuild or not index.exists() or any(meta.get(k) != v for k, v in wanted.items()):
            chunks = chunk_documents(dataset.corpus, settings.chunk_words, settings.overlap_words)
            meta = index.build(chunks, progress=_progress("Embedding chunks"), extra_meta=wanted)
        reranker = _reranker(settings) if any(r.rerank for r in runs) else None
        retriever = Retriever(
            index, reranker, candidates=args.candidates, rerank_depth=args.rerank_depth
        )
        results = evaluate(
            retriever,
            dataset,
            runs,
            progress=lambda name, n, total: _progress(f"Evaluating {name}")(n, total),
        )
    finally:
        index.close()

    report = {
        "dataset": dataset.name,
        "split": args.split,
        "queries": len(dataset.queries),
        "index": meta,
        "config": {
            "rerank_model": settings.rerank_model,
            "candidates_per_leg": args.candidates,
            "rerank_depth": args.rerank_depth,
            "rrf_k": 60,
        },
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
    }
    table = markdown_table(results)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"retrieval-{dataset.name}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / f"{stem}.md").write_text(
        f"# Retrieval on BEIR {dataset.name} ({args.split}, {len(dataset.queries)} queries)\n\n"
        f"{table}\n\nDense model: {meta['dense_model']} · reranker: {settings.rerank_model} · "
        f"{meta['chunks']} chunks of up to {settings.chunk_words} words "
        f"({settings.overlap_words} overlap) · {os.cpu_count()} CPU threads, no GPU\n"
    )
    print(table)
    print(f"\nWrote {args.out / stem}.json and .md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(prog="rag-assistant", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a folder of .txt, .md and .pdf files")
    p.add_argument("path", type=Path)
    p.add_argument("--index-dir", type=Path, default=settings.index_dir)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("search", help="search the index")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action="store_true", help="rerank with a cross-encoder")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.add_argument("--index-dir", type=Path, default=settings.index_dir)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("download", help="download a BEIR dataset, e.g. scifact")
    p.add_argument("name")
    p.add_argument("--dest", type=Path, default=Path("data"))
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("eval-retrieval", help="measure retrieval quality on a BEIR dataset")
    p.add_argument("--dataset", type=Path, default=Path("data/scifact"))
    p.add_argument("--split", default="test")
    p.add_argument(
        "--runs",
        default="bm25,dense,hybrid,hybrid+rerank",
        help="comma-separated MODE or MODE+rerank (default: %(default)s)",
    )
    p.add_argument("--candidates", type=int, default=100, help="results per leg before fusion")
    p.add_argument("--rerank-depth", type=int, default=30, help="results the reranker reorders")
    p.add_argument("--index-dir", type=Path, default=None)
    p.add_argument("--rebuild", action="store_true", help="rebuild the index even if it exists")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args, Settings())


if __name__ == "__main__":
    sys.exit(main())

"""Command line: index documents, search them, ask questions, serve the web app, and measure
retrieval quality."""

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

    return FastEmbedEmbedder(
        model or settings.dense_model, settings.model_cache_dir, threads=settings.embed_threads
    )


def _reranker(settings: Settings):
    from .rerank import CrossEncoderReranker

    return CrossEncoderReranker(
        settings.rerank_model, settings.model_cache_dir, threads=settings.embed_threads
    )


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    from .documents import load_directory
    from .index import HybridIndex

    if args.beir:
        from .evaluation import beir

        docs = beir.load_corpus(args.path)
    else:
        docs = load_directory(args.path)
    if not docs:
        print(f"No .txt, .md or .pdf files with text found in {args.path}", file=sys.stderr)
        return 1
    chunks = chunk_documents(docs, settings.chunk_words, settings.overlap_words)
    index = HybridIndex(
        args.index_dir,
        _embedder(settings),
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
    )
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
        qdrant_api_key=settings.qdrant_api_key,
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


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    from dataclasses import replace

    from .index import read_meta
    from .service import KnowledgeBase

    settings = replace(settings, index_dir=args.index_dir)
    if not read_meta(args.index_dir):
        print(
            f"No index in {args.index_dir}; run `rag-assistant ingest PATH` first", file=sys.stderr
        )
        return 1
    kb = KnowledgeBase(settings)
    final: dict = {}
    try:
        for event in kb.answerer.stream(
            args.question, k=args.k, mode=args.mode, rerank=args.rerank
        ):
            if event["type"] == "token" and not args.json:
                print(event["text"], end="", flush=True)
            elif event["type"] == "done":
                final = event
    finally:
        kb.close()

    if args.json:
        print(json.dumps({k: v for k, v in final.items() if k != "type"}, indent=2))
        return 0
    print("\n")
    for warning in final.get("warnings", []):
        print(f"! {warning}")
    how = final["method"] if final["method"] != "llm" else f"llm: {final['model']}"
    timings = ", ".join(f"{name} {ms:.0f} ms" for name, ms in final["timings_ms"].items())
    print(f"({how}; {timings})\n")
    for source in final["sources"]:
        mark = "*" if source["cited"] else " "
        title = source["title"] or source["doc_id"]
        print(f"{mark}[{source['number']}] {title}  ({source['source']})")
        print(textwrap.indent(textwrap.fill(textwrap.shorten(source["text"], 300), 96), "     "))
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .api import create_app

    # One process: the embedded index lives in memory and is changed in place.
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        log_config=None,
        proxy_headers=False,
        timeout_graceful_shutdown=10,
    )
    return 0


def cmd_fetch_models(args: argparse.Namespace, settings: Settings) -> int:
    embedder = _embedder(settings)
    print(f"Embedding model ready: {embedder.name} ({embedder.dim} dimensions)")
    if args.rerank:
        print(f"Reranker ready: {_reranker(settings).name}")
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
        qdrant_api_key=settings.qdrant_api_key,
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
    p.add_argument(
        "--beir", action="store_true", help="PATH is a BEIR dataset: index its corpus.jsonl"
    )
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

    p = sub.add_parser("ask", help="answer a question from the index, with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None, help="passages to answer from")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action="store_true", help="rerank with a cross-encoder")
    p.add_argument("--json", action="store_true", help="print the answer as JSON")
    p.add_argument("--index-dir", type=Path, default=settings.index_dir)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="run the web app and HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8000))
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("fetch-models", help="download the models into the model cache")
    p.add_argument("--rerank", action="store_true", help="also fetch the reranker")
    p.set_defaults(func=cmd_fetch_models)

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
    settings = Settings()
    try:
        settings.validate()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())

"""Download and load BEIR datasets (https://github.com/beir-cellar/beir)."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ..documents import Document

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass
class BeirDataset:
    name: str
    corpus: list[Document]
    queries: dict[str, str]  # only queries that have relevance judgements in the split
    qrels: dict[str, dict[str, int]]  # query id -> {document id: relevance}


def download(name: str, dest: Path) -> Path:
    """Download and unpack a BEIR dataset into dest/name, unless it is already there."""
    target = Path(dest) / name
    if (target / "corpus.jsonl").exists():
        return target
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    dest_resolved = Path(dest).resolve()
    for member in archive.namelist():
        if not (dest_resolved / member).resolve().is_relative_to(dest_resolved):
            raise ValueError(f"unsafe path in archive: {member}")
    archive.extractall(dest)
    return target


def load_corpus(path: Path) -> list[Document]:
    """The documents of a BEIR dataset (its corpus.jsonl)."""
    with (Path(path) / "corpus.jsonl").open(encoding="utf-8") as f:
        return [
            Document(
                id=str(d["_id"]), text=d["text"], title=d.get("title", ""), source=str(d["_id"])
            )
            for d in map(json.loads, f)
        ]


def load(path: Path, split: str = "test") -> BeirDataset:
    path = Path(path)
    corpus = load_corpus(path)
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    with (path / "queries.jsonl").open(encoding="utf-8") as f:
        all_queries = {str(q["_id"]): q["text"] for q in map(json.loads, f)}
    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return BeirDataset(name=path.name, corpus=corpus, queries=queries, qrels=qrels)

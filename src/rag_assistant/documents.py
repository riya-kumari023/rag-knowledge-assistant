"""Documents, chunks, and loaders for files on disk."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Document:
    """A whole source document, before chunking."""

    id: str
    text: str
    title: str = ""
    source: str = ""


@dataclass(frozen=True)
class Chunk:
    """A piece of a document: small enough to embed, and the unit shown as a citation."""

    id: str
    doc_id: str
    text: str
    title: str = ""
    position: int = 0
    source: str = ""

    def embedding_text(self) -> str:
        """The text that gets indexed. The title gives a chunk context it would otherwise lack."""
        return f"{self.title}\n{self.text}" if self.title else self.text


_MD_HEADING = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def load_file(path: Path, root: Path) -> Document | None:
    """Load one .txt, .md or .pdf file; return None for other or empty files."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return None
    if suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return None
    title = path.stem.replace("_", " ").replace("-", " ")
    if suffix == ".md" and (heading := _MD_HEADING.search(text)):
        title = heading.group(1).strip()
    rel = path.relative_to(root).as_posix()
    return Document(id=rel, text=text, title=title, source=rel)


def load_directory(root: str | Path) -> list[Document]:
    """Load every supported file under root (or root itself if it is a file), skipping dotfiles."""
    root = Path(root)
    if root.is_file():
        doc = load_file(root, root.parent)
        return [doc] if doc else []
    docs = []
    for path in sorted(root.rglob("*")):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.is_file() and (doc := load_file(path, root)):
            docs.append(doc)
    return docs

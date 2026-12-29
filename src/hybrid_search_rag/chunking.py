"""Step 01 (part 1): load internal docs and split them into chunks with stable IDs."""

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import Chunk, embed_text

DOC_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


def iter_documents(docs_dir: Path) -> Iterable[tuple[str, str]]:
    """Yield (relative path, text) for every supported file under docs_dir, in a stable order."""
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in DOC_SUFFIXES:
            yield path.relative_to(docs_dir).as_posix(), path.read_text(encoding="utf-8")


def chunk_id(source: str, start_index: int, embedded: str) -> str:
    """Hash of the text that is embedded, so whatever changes a vector also changes its ID.

    Ingest and `--no-embed` compare only IDs: this is how they notice an outdated vector.
    """
    digest = hashlib.sha256(f"{source}\x00{start_index}\x00{embedded}".encode()).hexdigest()
    return digest[:24]


def _title_and_headings(source: str, text: str) -> tuple[str, list[tuple[int, str]]]:
    headings = [(m.start(), m.group(2).strip()) for m in _HEADING.finditer(text)]
    title = next((h for _, h in headings), None) or Path(source).stem.replace("-", " ").title()
    return title, headings


def _section_at(headings: list[tuple[int, str]], position: int) -> str:
    section = ""
    for start, heading in headings:
        if start > position:
            break
        section = heading
    return section


def split_document(source: str, text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    title, headings = _title_and_headings(source, text)
    chunks: list[Chunk] = []
    for doc in splitter.create_documents([text]):
        body = doc.page_content.strip()
        if not body:
            continue
        start = int(doc.metadata.get("start_index", 0))
        section = _section_at(headings, start)
        chunks.append(
            Chunk(
                id=chunk_id(source, start, embed_text(title, section, body)),
                source=source,
                title=title,
                section=section,
                start_index=start,
                text=body,
            )
        )
    return chunks


def chunk_corpus(docs_dir: Path, chunk_size: int = 900, chunk_overlap: int = 150) -> list[Chunk]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    chunks: list[Chunk] = []
    for source, text in iter_documents(docs_dir):
        chunks.extend(split_document(source, text, chunk_size, chunk_overlap))
    return chunks

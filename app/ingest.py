"""Ingestion pipeline: load PDFs/.txt/.md from the data folder, chunk, embed,
and upsert into the vector store.

Usage:
    python -m app.ingest              # ingest ./data
    python -m app.ingest --reset      # wipe the collection first
    python -m app.ingest --data-dir path/to/docs
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from app.chunking import recursive_chunk
from app.config import get_settings
from app.embeddings import get_embedder
from app.vectorstore import get_vector_store

SUPPORTED = {".txt", ".md", ".pdf"}


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_id(source: str, index: int, text: str) -> str:
    # Stable across re-ingestion runs so upserts overwrite instead of duplicating.
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{source}::{index}::{digest}"


def ingest(data_dir: str | None = None, reset: bool = False) -> int:
    s = get_settings()
    root = Path(data_dir or s.data_dir)
    if not root.exists():
        raise SystemExit(f"Data directory not found: {root}")

    store = get_vector_store()
    if reset:
        store.reset()
        print("Collection reset.")

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No {sorted(SUPPORTED)} files found in {root}")

    embedder = get_embedder()
    total = 0
    for path in files:
        text = load_document(path)
        chunks = recursive_chunk(text, s.chunk_size, s.chunk_overlap)
        if not chunks:
            print(f"  skipped (empty): {path.name}")
            continue
        source = str(path.relative_to(root))
        ids = [chunk_id(source, i, c) for i, c in enumerate(chunks)]
        metas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
        embeddings = embedder.embed_documents(chunks)
        store.upsert(ids, chunks, embeddings, metas)
        total += len(chunks)
        print(f"  {path.name}: {len(chunks)} chunks")

    print(f"Ingested {total} chunks from {len(files)} files. Collection size: {store.count()}")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--reset", action="store_true", help="wipe the collection before ingesting")
    args = parser.parse_args()
    ingest(args.data_dir, args.reset)

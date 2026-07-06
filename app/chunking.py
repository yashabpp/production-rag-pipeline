"""Recursive character chunking with configurable size/overlap."""

from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def recursive_chunk(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text on the coarsest separator that yields pieces <= chunk_size,
    recursing into finer separators for oversized pieces, then merge adjacent
    pieces back together with overlap."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    pieces = _split(text, chunk_size, SEPARATORS)
    return _merge(pieces, chunk_size, chunk_overlap)


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0]
    rest = separators[1:]
    if sep == "":
        # Hard character split as a last resort.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = [p + sep for p in text.split(sep)]
    # Restore the original tail (split adds a trailing separator).
    if parts and not text.endswith(sep):
        parts[-1] = parts[-1][: -len(sep)]

    out: list[str] = []
    for part in parts:
        if len(part) <= chunk_size:
            if part.strip():
                out.append(part)
        else:
            out.extend(_split(part, chunk_size, rest))
    return out


def _merge(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= chunk_size:
            current += piece
            continue
        if current.strip():
            chunks.append(current.strip())
        # Seed the next chunk with the tail of the previous one for overlap.
        overlap = current[-chunk_overlap:] if chunk_overlap else ""
        current = overlap + piece
        # If a single piece is still too big (rare), flush it directly.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].strip())
            current = current[chunk_size - chunk_overlap :]
    if current.strip():
        chunks.append(current.strip())
    return chunks

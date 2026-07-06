"""Hybrid retrieval: dense vector similarity + BM25 keyword search, fused with
Reciprocal Rank Fusion (RRF). Also supports plain vector mode for eval baselines."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from app.embeddings import get_embedder
from app.vectorstore import StoredChunk, get_vector_store

RRF_K = 60  # standard RRF damping constant


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)
    fused_score: float = 0.0
    vector_score: float | None = None   # cosine similarity [0, 1]
    bm25_rank: int | None = None
    confidence: float = 0.0             # set by the reranker (or vector_score fallback)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self):
        self.store = get_vector_store()
        self.embedder = get_embedder()
        self._bm25: BM25Okapi | None = None
        self._corpus: list[StoredChunk] = []

    def refresh_bm25(self) -> None:
        """(Re)build the BM25 index from the vector store contents. Call after ingestion."""
        self._corpus = self.store.get_all()
        if self._corpus:
            self._bm25 = BM25Okapi([_tokenize(c.text) for c in self._corpus])
        else:
            self._bm25 = None

    def _ensure_bm25(self) -> None:
        if self._bm25 is None:
            self.refresh_bm25()

    def _vector_search(self, query: str, k: int) -> list[StoredChunk]:
        return self.store.query(self.embedder.embed_query(query), k)

    def _bm25_search(self, query: str, k: int) -> list[StoredChunk]:
        self._ensure_bm25()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._corpus[i] for i in ranked if scores[i] > 0]

    def retrieve(self, query: str, k: int, mode: str = "hybrid") -> list[RetrievedChunk]:
        vec_hits = self._vector_search(query, k)

        if mode == "vector":
            return [self._to_retrieved(c, fused=c.score, vec=c.score) for c in vec_hits]

        # Hybrid: fuse vector and BM25 rankings with RRF.
        bm25_hits = self._bm25_search(query, k)
        fused: dict[str, RetrievedChunk] = {}

        for rank, c in enumerate(vec_hits):
            rc = fused.setdefault(c.id, self._to_retrieved(c, fused=0.0, vec=c.score))
            rc.fused_score += 1.0 / (RRF_K + rank + 1)

        for rank, c in enumerate(bm25_hits):
            rc = fused.setdefault(c.id, self._to_retrieved(c, fused=0.0))
            rc.bm25_rank = rank + 1
            rc.fused_score += 1.0 / (RRF_K + rank + 1)

        return sorted(fused.values(), key=lambda r: r.fused_score, reverse=True)[:k]

    @staticmethod
    def _to_retrieved(c: StoredChunk, fused: float, vec: float | None = None) -> RetrievedChunk:
        return RetrievedChunk(
            id=c.id,
            text=c.text,
            source=c.metadata.get("source", "unknown"),
            metadata=c.metadata,
            fused_score=fused,
            vector_score=vec if vec is not None else (c.score or None),
        )

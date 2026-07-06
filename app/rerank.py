"""Reranking backends. Each takes the query + candidate chunks and returns the
top-n reordered, with a normalized confidence in [0, 1] set on every chunk.
That confidence drives the insufficient-context gate and model routing."""

from __future__ import annotations

import json
import math
from typing import Protocol

from app.config import get_settings
from app.retrieval import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """cross-encoder/ms-marco-MiniLM-L-6-v2 — small, fast, runs locally."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self._model = CrossEncoder(model_name or get_settings().cross_encoder_model)

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        logits = self._model.predict([(query, c.text) for c in chunks])
        for c, logit in zip(chunks, logits):
            c.confidence = 1.0 / (1.0 + math.exp(-float(logit)))  # sigmoid -> [0, 1]
        return sorted(chunks, key=lambda c: c.confidence, reverse=True)[:top_n]


class LLMReranker:
    """Uses the cheap model to score relevance 0-10 per chunk. Slower and costs
    tokens, but needs no local model — useful on small deploy instances."""

    def __init__(self):
        import anthropic

        self._client = anthropic.Anthropic()
        self._model = get_settings().cheap_model

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        numbered = "\n\n".join(f"[{i}] {c.text[:800]}" for i, c in enumerate(chunks))
        schema = {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "score": {"type": "integer"},
                        },
                        "required": ["index", "score"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["scores"],
            "additionalProperties": False,
        }
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            output_config={"format": {"type": "json_schema", "schema": schema}},
            messages=[{
                "role": "user",
                "content": (
                    "Score how relevant each passage is to the query on a 0-10 scale "
                    "(10 = directly answers it, 0 = unrelated). Score every passage.\n\n"
                    f"Query: {query}\n\nPassages:\n{numbered}"
                ),
            }],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        scores = {s["index"]: s["score"] for s in json.loads(text)["scores"]}
        for i, c in enumerate(chunks):
            c.confidence = max(0.0, min(10.0, float(scores.get(i, 0)))) / 10.0
        return sorted(chunks, key=lambda c: c.confidence, reverse=True)[:top_n]


class NoopReranker:
    """Keeps retrieval order; confidence falls back to vector similarity."""

    def rerank(self, query, chunks, top_n):
        for c in chunks:
            c.confidence = c.vector_score or 0.0
        return chunks[:top_n]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        kind = get_settings().reranker
        _reranker = {
            "cross_encoder": CrossEncoderReranker,
            "llm": LLMReranker,
            "none": NoopReranker,
        }.get(kind, NoopReranker)()
    return _reranker

"""Answer generation with Claude: numbered-context prompt, [n] citations,
confidence gating (refuse instead of hallucinate), routing, and cost logging."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import anthropic

from app.config import get_settings
from app.cost_tracker import log_query
from app.rerank import get_reranker
from app.retrieval import RetrievedChunk, Retriever
from app.router import choose_model

INSUFFICIENT_MESSAGE = (
    "I don't have enough information in the indexed documents to answer this "
    "question reliably."
)

_SYSTEM = """You are a question-answering assistant. Answer ONLY from the numbered \
context passages provided. Rules:
- Cite passages inline with bracketed numbers, e.g. [1] or [2][3], for every claim.
- Be concise and factual. Do not use outside knowledge.
- If the passages do not contain the answer, reply with exactly: INSUFFICIENT_CONTEXT"""


@dataclass
class Citation:
    n: int
    chunk_id: str
    source: str
    snippet: str
    confidence: float


@dataclass
class QueryResult:
    answer: str
    answered: bool
    model: str | None
    routing_reason: str
    retrieval_confidence: float
    citations: list[Citation] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0


_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    blocks = "\n\n".join(
        f"[{i + 1}] (source: {c.source})\n{c.text}" for i, c in enumerate(chunks)
    )
    return f"Context passages:\n\n{blocks}\n\nQuestion: {question}"


def answer_query(question: str, mode: str | None = None, retriever: Retriever | None = None) -> QueryResult:
    s = get_settings()
    started = time.monotonic()
    retriever = retriever or Retriever()

    candidates = retriever.retrieve(question, k=s.top_k, mode=mode or s.retrieval_mode)
    chunks = get_reranker().rerank(question, candidates, top_n=s.rerank_top_n)
    confidence = max((c.confidence for c in chunks), default=0.0)

    # Gate 1: retrieval scores too low -> refuse without spending LLM tokens.
    if not chunks or confidence < s.insufficient_threshold:
        latency = int((time.monotonic() - started) * 1000)
        log_query(question, "none", "refused: retrieval below threshold", confidence, 0, 0, latency, False)
        return QueryResult(
            answer=INSUFFICIENT_MESSAGE, answered=False, model=None,
            routing_reason="refused: retrieval below threshold",
            retrieval_confidence=confidence, latency_ms=latency,
        )

    model, reason = choose_model(question, confidence)

    resp = get_client().messages.create(
        model=model,
        max_tokens=s.answer_max_tokens,
        system=_SYSTEM,
        messages=[{"role": "user", "content": _build_prompt(question, chunks)}],
    )
    text = next((b.text for b in resp.content if b.type == "text"), "").strip()
    latency = int((time.monotonic() - started) * 1000)

    # Gate 2: the model itself judged the context insufficient.
    answered = "INSUFFICIENT_CONTEXT" not in text
    if not answered:
        text = INSUFFICIENT_MESSAGE

    cost = log_query(question, model, reason, confidence,
                     resp.usage.input_tokens, resp.usage.output_tokens, latency, answered)

    # Return only the chunks the model cited; if it cited none explicitly,
    # keep all context chunks visible.
    citations: list[Citation] = []
    if answered:
        cited_ns = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
        citations = [
            Citation(n=i + 1, chunk_id=c.id, source=c.source,
                     snippet=c.text[:240], confidence=round(c.confidence, 4))
            for i, c in enumerate(chunks)
            if not cited_ns or (i + 1) in cited_ns
        ]

    return QueryResult(
        answer=text, answered=answered, model=model, routing_reason=reason,
        retrieval_confidence=round(confidence, 4), citations=citations,
        input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
        cost_usd=round(cost, 6), latency_ms=latency,
    )

"""FastAPI app: POST /query answers questions over the indexed documents.

Run locally:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import cost_tracker
from app.generation import answer_query
from app.retrieval import Retriever

_retriever: Retriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _retriever
    _retriever = Retriever()
    _retriever.refresh_bm25()
    yield


app = FastAPI(title="RAG API", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: str | None = Field(default=None, pattern="^(hybrid|vector)$")


class CitationOut(BaseModel):
    n: int
    chunk_id: str
    source: str
    snippet: str
    confidence: float


class QueryResponse(BaseModel):
    answer: str
    answered: bool
    model: str | None
    routing_reason: str
    retrieval_confidence: float
    citations: list[CitationOut]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if _retriever is None or _retriever.store.count() == 0:
        raise HTTPException(
            status_code=409,
            detail="No documents indexed. Run `python -m app.ingest` first.",
        )
    result = answer_query(req.question, mode=req.mode, retriever=_retriever)
    return QueryResponse(
        answer=result.answer,
        answered=result.answered,
        model=result.model,
        routing_reason=result.routing_reason,
        retrieval_confidence=result.retrieval_confidence,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=result.cost_usd,
        latency_ms=result.latency_ms,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed_chunks": _retriever.store.count() if _retriever else 0,
    }


@app.get("/stats")
def stats():
    return cost_tracker.summary()


@app.get("/")
def index():
    return FileResponse("static/index.html")

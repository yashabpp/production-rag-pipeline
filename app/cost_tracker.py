"""Per-query token usage and cost logging to a local SQLite table."""

from __future__ import annotations

import os
import sqlite3
import time

from app.config import get_settings

# USD per 1M tokens (input, output). Base sticker prices; Sonnet 5 has an
# introductory $2/$10 rate through 2026-08-31 — we log the base rate.
PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-8": (5.00, 25.00),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    question TEXT NOT NULL,
    model TEXT NOT NULL,
    routing_reason TEXT,
    retrieval_confidence REAL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms INTEGER,
    answered INTEGER NOT NULL DEFAULT 1
);
"""


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICING.get(model, (0.0, 0.0))
    return (input_tokens * inp + output_tokens * out) / 1_000_000


def _connect() -> sqlite3.Connection:
    path = get_settings().cost_db_path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA)
    return conn


def log_query(question: str, model: str, routing_reason: str, retrieval_confidence: float,
              input_tokens: int, output_tokens: int, latency_ms: int, answered: bool) -> float:
    cost = estimate_cost(model, input_tokens, output_tokens)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO query_log (ts, question, model, routing_reason, retrieval_confidence,"
            " input_tokens, output_tokens, cost_usd, latency_ms, answered)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), question, model, routing_reason, retrieval_confidence,
             input_tokens, output_tokens, cost, latency_ms, int(answered)),
        )
    return cost


def summary() -> dict:
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(SUM(input_tokens), 0),"
            " COALESCE(SUM(output_tokens), 0) FROM query_log"
        ).fetchone()
        by_model = conn.execute(
            "SELECT model, COUNT(*), COALESCE(SUM(cost_usd), 0) FROM query_log GROUP BY model"
        ).fetchall()
    return {
        "total_queries": row[0],
        "total_cost_usd": round(row[1], 6),
        "total_input_tokens": row[2],
        "total_output_tokens": row[3],
        "by_model": [
            {"model": m, "queries": n, "cost_usd": round(c, 6)} for m, n, c in by_model
        ],
    }

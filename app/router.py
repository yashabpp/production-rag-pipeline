"""Cost-aware model routing: cheap model (Haiku) by default, escalate to the
strong model (Sonnet) when retrieval confidence is low or the query looks complex."""

from __future__ import annotations

import re

from app.config import get_settings

_COMPLEX_MARKERS = re.compile(
    r"\b(compare|contrast|difference|differences|why|explain|analyze|analyse|evaluate|"
    r"trade-?offs?|pros and cons|step[- ]by[- ]step|implications?|synthesize|summarize .* and)\b",
    re.IGNORECASE,
)


def is_complex(question: str) -> bool:
    if len(question.split()) > 30:
        return True
    if question.count("?") > 1:
        return True
    return bool(_COMPLEX_MARKERS.search(question))


def choose_model(question: str, retrieval_confidence: float) -> tuple[str, str]:
    """Returns (model_id, reason)."""
    s = get_settings()
    if retrieval_confidence < s.escalate_threshold:
        return s.strong_model, f"low retrieval confidence ({retrieval_confidence:.2f} < {s.escalate_threshold})"
    if is_complex(question):
        return s.strong_model, "query flagged as complex"
    return s.cheap_model, f"high confidence ({retrieval_confidence:.2f}), simple query"

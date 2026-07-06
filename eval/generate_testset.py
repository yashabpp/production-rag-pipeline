"""Generate a synthetic Q&A test set from the ingested corpus.

Each item records the source chunk id, giving ground truth for retrieval
precision/recall. Uses the cheap model with structured outputs.

Usage:
    python -m eval.generate_testset            # 50 pairs -> eval/testset.json
    python -m eval.generate_testset --n 20
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import anthropic

from app.config import get_settings
from app.vectorstore import get_vector_store

OUT_PATH = Path("eval/testset.json")

_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["question", "answer"],
    "additionalProperties": False,
}

_PROMPT = """Read this passage and write ONE question that can be answered from it alone, \
plus a concise reference answer.

Rules:
- The question must be self-contained (no "according to the passage" or "this document").
- Prefer specific, factual questions over vague ones.
- The answer must be fully supported by the passage.

Passage:
{chunk}"""


def generate(n: int, seed: int = 42) -> list[dict]:
    s = get_settings()
    client = anthropic.Anthropic()
    chunks = get_vector_store().get_all()
    if not chunks:
        raise SystemExit("No chunks indexed. Run `python -m app.ingest` first.")

    rng = random.Random(seed)
    if n <= len(chunks):
        picks = rng.sample(chunks, n)
    else:
        # More questions than chunks: cycle through the corpus, shuffled.
        picks = []
        while len(picks) < n:
            pool = chunks[:]
            rng.shuffle(pool)
            picks.extend(pool)
        picks = picks[:n]

    testset = []
    for i, chunk in enumerate(picks, 1):
        resp = client.messages.create(
            model=s.cheap_model,
            max_tokens=512,
            output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[{"role": "user", "content": _PROMPT.format(chunk=chunk.text)}],
        )
        qa = json.loads(next(b.text for b in resp.content if b.type == "text"))
        testset.append({
            "id": f"q{i:03d}",
            "question": qa["question"],
            "reference_answer": qa["answer"],
            "source_chunk_id": chunk.id,
            "source": chunk.metadata.get("source", "unknown"),
        })
        print(f"  [{i}/{n}] {qa['question'][:80]}")

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(testset, indent=2), encoding="utf-8")
    print(f"Wrote {len(testset)} Q&A pairs to {OUT_PATH}")
    return testset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.n, args.seed)

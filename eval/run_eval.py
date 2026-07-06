"""Evaluation harness: compares hybrid retrieval vs plain vector search.

For each test question and each retrieval mode it measures:
  - Retrieval: recall@k (gold chunk retrieved), precision@k, and MRR.
  - Answer quality: LLM-as-judge faithfulness and relevance on a 1-5 scale.

Outputs eval/report.md and eval/report.json.

Usage:
    python -m eval.run_eval                    # full run (generates answers; costs tokens)
    python -m eval.run_eval --retrieval-only   # free: skips generation + judging
    python -m eval.run_eval --limit 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import anthropic

from app.config import get_settings
from app.generation import answer_query
from app.retrieval import Retriever

TESTSET_PATH = Path("eval/testset.json")
REPORT_MD = Path("eval/report.md")
REPORT_JSON = Path("eval/report.json")

MODES = ["vector", "hybrid"]

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithfulness": {"type": "integer"},
        "relevance": {"type": "integer"},
        "rationale": {"type": "string"},
    },
    "required": ["faithfulness", "relevance", "rationale"],
    "additionalProperties": False,
}

_JUDGE_PROMPT = """You are grading a RAG system's answer. Score two dimensions on a 1-5 scale:

faithfulness — is every claim in the answer supported by the retrieved context?
  5 = fully grounded, 3 = mostly grounded with minor unsupported detail, 1 = contradicts or invents facts.
relevance — does the answer actually address the question?
  5 = complete and on-point, 3 = partially addresses it, 1 = off-topic or non-answer.

If the system refused ("insufficient context"), score relevance 1 and faithfulness 5 only
when the reference answer shows the question WAS answerable; if it truly wasn't answerable,
score both 5.

Question: {question}
Reference answer: {reference}
Retrieved context:
{context}
System answer: {answer}"""


def judge(client, model: str, question: str, reference: str, context: str, answer: str) -> dict:
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        output_config={"format": {"type": "json_schema", "schema": _JUDGE_SCHEMA}},
        messages=[{
            "role": "user",
            "content": _JUDGE_PROMPT.format(
                question=question, reference=reference, context=context[:6000], answer=answer
            ),
        }],
    )
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    out["faithfulness"] = max(1, min(5, out["faithfulness"]))
    out["relevance"] = max(1, min(5, out["relevance"]))
    return out


def run(limit: int | None = None, retrieval_only: bool = False) -> dict:
    if not TESTSET_PATH.exists():
        raise SystemExit("eval/testset.json not found. Run `python -m eval.generate_testset` first.")
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    if limit:
        testset = testset[:limit]

    s = get_settings()
    client = anthropic.Anthropic() if not retrieval_only else None
    retriever = Retriever()
    retriever.refresh_bm25()
    k = s.top_k

    results: dict[str, dict] = {}
    for mode in MODES:
        print(f"\n=== mode: {mode} ===")
        rows = []
        for i, item in enumerate(testset, 1):
            q, gold = item["question"], item["source_chunk_id"]
            retrieved = retriever.retrieve(q, k=k, mode=mode)
            ids = [c.id for c in retrieved]
            hit = gold in ids
            rank = ids.index(gold) + 1 if hit else None
            row = {
                "id": item["id"],
                "hit": hit,
                "rank": rank,
                "rr": 1.0 / rank if rank else 0.0,
            }

            if not retrieval_only:
                result = answer_query(q, mode=mode, retriever=retriever)
                context = "\n\n".join(f"[{c.n}] {c.snippet}" for c in result.citations) or "(none)"
                scores = judge(client, s.judge_model, q, item["reference_answer"],
                               context, result.answer)
                row.update({
                    "answered": result.answered,
                    "model": result.model,
                    "cost_usd": result.cost_usd,
                    "faithfulness": scores["faithfulness"],
                    "relevance": scores["relevance"],
                })
            rows.append(row)
            print(f"  [{i}/{len(testset)}] hit={hit}" +
                  (f" faith={row.get('faithfulness')} rel={row.get('relevance')}" if not retrieval_only else ""))

        summary = {
            "n": len(rows),
            "recall_at_k": round(sum(r["hit"] for r in rows) / len(rows), 4),
            "precision_at_k": round(sum(r["hit"] for r in rows) / len(rows) / k, 4),
            "mrr": round(sum(r["rr"] for r in rows) / len(rows), 4),
            "k": k,
        }
        if not retrieval_only:
            answered = [r for r in rows if "faithfulness" in r]
            summary.update({
                "avg_faithfulness": round(statistics.mean(r["faithfulness"] for r in answered), 2),
                "avg_relevance": round(statistics.mean(r["relevance"] for r in answered), 2),
                "answered_rate": round(sum(r["answered"] for r in answered) / len(answered), 4),
                "total_answer_cost_usd": round(sum(r["cost_usd"] for r in answered), 6),
            })
        results[mode] = {"summary": summary, "rows": rows}
        print(f"  summary: {summary}")

    _write_report(results, retrieval_only)
    return results


def _write_report(results: dict, retrieval_only: bool) -> None:
    REPORT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def fmt(mode: str, key: str) -> str:
        v = results[mode]["summary"].get(key)
        return str(v) if v is not None else "—"

    metrics = ["recall_at_k", "precision_at_k", "mrr"]
    if not retrieval_only:
        metrics += ["avg_faithfulness", "avg_relevance", "answered_rate", "total_answer_cost_usd"]

    lines = [
        "# RAG Evaluation Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"Questions: {results['vector']['summary']['n']}, k={results['vector']['summary']['k']}",
        "",
        "| Metric | Vector only | Hybrid (vector + BM25) |",
        "|---|---|---|",
    ]
    for m in metrics:
        lines.append(f"| {m} | {fmt('vector', m)} | {fmt('hybrid', m)} |")
    lines += [
        "",
        "- **recall@k**: fraction of questions whose gold source chunk appears in the top-k retrieved.",
        "- **precision@k**: with one gold chunk per question this equals recall@k / k.",
        "- **MRR**: mean reciprocal rank of the gold chunk (0 when not retrieved).",
        "- **faithfulness / relevance**: LLM-as-judge scores, 1-5 scale.",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {REPORT_MD} and {REPORT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N questions")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip answer generation and judging (no API cost)")
    args = parser.parse_args()
    run(args.limit, args.retrieval_only)

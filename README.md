# RAG App

A retrieval-augmented generation app for querying your own documents. It combines vector search with BM25 keyword search, reranks the results with a cross-encoder, and routes each query to either Claude Haiku or Sonnet depending on how confident the retrieval is and how complex the question looks. Every query gets logged to SQLite with token counts and cost.

## How it works

Documents get chunked and embedded during ingestion, then stored in Chroma. When a query comes in, it's run through both vector search and BM25 keyword search, and the two result sets get merged using reciprocal rank fusion. The merged results go through a reranker, which produces a confidence score for each chunk.

If that confidence is too low, the app just tells you it doesn't have enough context and skips the LLM call entirely, so you're not paying for an answer that would probably be wrong anyway. If confidence is high and the question looks simple, it goes to Haiku. Otherwise it goes to Sonnet.

## Project layout

- `app/config.py` - settings, loaded from env vars or `.env`
- `app/ingest.py` - loads, chunks, embeds, and upserts documents (`python -m app.ingest`)
- `app/chunking.py` - recursive character chunking
- `app/embeddings.py` - embedding interface, defaults to local sentence-transformers
- `app/vectorstore.py` - vector store abstraction over Chroma (swap in Pinecone or Qdrant here)
- `app/retrieval.py` - hybrid retrieval (vector + BM25 + RRF)
- `app/rerank.py` - cross-encoder, LLM, or no-op reranking
- `app/router.py` - Haiku vs Sonnet routing logic
- `app/generation.py` - prompting, citations, insufficient-context handling
- `app/cost_tracker.py` - SQLite cost/token logging
- `app/main.py` - FastAPI app (`POST /query`, `GET /health`, `GET /stats`)
- `static/index.html` - basic browser UI
- `eval/generate_testset.py` - builds synthetic Q&A pairs with known answer chunks
- `eval/run_eval.py` - compares hybrid vs vector-only retrieval

## Setup

Needs Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env             # then add your ANTHROPIC_API_KEY
```

The first run downloads two small local models (about 170 MB combined): the embedding model (all-MiniLM-L6-v2) and the cross-encoder reranker. There's no embeddings API from Anthropic, so embeddings run locally and don't cost anything.

### Ingest documents

Put `.pdf`, `.txt`, or `.md` files in `data/` (there are three sample docs on renewable energy already there), then run:

```bash
python -m app.ingest               # add --reset to wipe and rebuild the index
```

### Run it

```bash
uvicorn app.main:app --reload
```

The UI is at http://127.0.0.1:8000. Or hit the API directly:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Why has LFP overtaken NMC for stationary storage?"}'
```

You'll get back the answer, citations (chunk id, source file, snippet, confidence), which model handled it and why, token counts, and cost. `GET /stats` shows cumulative spend from the cost log at `storage/costs.sqlite3`.

### Evaluate

```bash
python -m eval.generate_testset          # generates ~50 Q&A pairs from your docs
python -m eval.run_eval                  # full eval, costs a few cents in API calls
python -m eval.run_eval --retrieval-only # free, retrieval metrics only
```

This writes `eval/report.md`, comparing hybrid retrieval against plain vector search on recall@k, precision@k, MRR, and LLM-judged faithfulness/relevance.

## Some notes on the design

Hybrid search exists because dense vectors are good at catching paraphrases but miss exact terms like part numbers or acronyms, and BM25 is the opposite. Fusing the two rankings with reciprocal rank fusion (k=60) sidesteps the problem of trying to normalize scores from two very different systems.

Confidence is just the reranker's output score. It's used for two things: below 0.15 (`INSUFFICIENT_THRESHOLD`) the app won't call the LLM at all, and below 0.55 (`ESCALATE_THRESHOLD`) the query gets bumped up to Sonnet instead of Haiku. There's a second hallucination guard too - the prompt tells the model to say `INSUFFICIENT_CONTEXT` if the passages don't actually answer the question, and the app catches that and turns it into a refusal.

The vector store is behind a small abstract class in `app/vectorstore.py` (upsert, query, get_all, count, reset), so swapping Chroma for Pinecone or Qdrant just means writing one new implementation and changing `get_vector_store()`.

Cost tracking writes every query's model, tokens, cost, routing reason, confidence, and latency to SQLite, so you can go back and analyze spend later.

## Configuration

Everything can be set through env vars, see `.env.example`. That covers chunk size/overlap, top-k, which reranker to use (`cross_encoder`, `llm`, or `none`), retrieval mode (`hybrid` or `vector`), the confidence thresholds, and which models to use.

## Deploying on Render

There's a `render.yaml` included. Push the repo to GitHub, create a Blueprint service on Render pointing at it, and set `ANTHROPIC_API_KEY` in the Render dashboard.

A few things worth knowing: the start command runs ingestion against the bundled `data/` folder on every boot, then starts uvicorn. The local embedding and reranker models want roughly 1.5-2 GB of RAM, so use at least the standard plan, or set `RERANKER=llm` to score with Haiku instead and cut the memory footprint. Also, Render's disk is ephemeral unless you attach a persistent one, so ingestion rebuilds the index on every deploy and the cost log resets too. If you need either to survive deploys, attach a disk at `storage/`.

## Swapping pieces out

| Component | Default | Swap to |
|---|---|---|
| Vector DB | Chroma (local) | Implement `VectorStore` in `app/vectorstore.py` for Pinecone/Qdrant |
| Embeddings | sentence-transformers (local) | Implement `Embedder` in `app/embeddings.py`, e.g. Voyage AI |
| Reranker | cross-encoder (local) | `RERANKER=llm` (scored by Haiku) or `none` |
| Models | Haiku 4.5 / Sonnet 5 | `CHEAP_MODEL` / `STRONG_MODEL` env vars |

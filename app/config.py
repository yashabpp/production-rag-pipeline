"""Central configuration, loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""

    # Models — Haiku for cheap/high-confidence routes, Sonnet for escalation.
    cheap_model: str = "claude-haiku-4-5"
    strong_model: str = "claude-sonnet-5"
    judge_model: str = "claude-sonnet-5"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 12                  # candidates fetched before reranking
    rerank_top_n: int = 4            # chunks passed to the LLM after reranking
    retrieval_mode: str = "hybrid"   # "hybrid" | "vector"
    reranker: str = "cross_encoder"  # "cross_encoder" | "llm" | "none"

    # Confidence gates (0-1). Below insufficient -> refuse to answer.
    # Below escalate -> route to the strong model.
    insufficient_threshold: float = 0.15
    escalate_threshold: float = 0.55

    # Generation
    answer_max_tokens: int = 1024

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    data_dir: str = "data"
    chroma_dir: str = "storage/chroma"
    collection_name: str = "documents"
    cost_db_path: str = "storage/costs.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Application configuration via pydantic-settings.

All values can be overridden through environment variables or a local `.env`
file (see `.env.example`). Secrets are wrapped in `SecretStr` so they never
appear in logs or reprs.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for rag-showoff."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Models (revisions are pinned in the index manifest and Space payload).
    llm_id: str = "Qwen/Qwen3.5-9B"
    llm_revision: str = "main"
    embedding_model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_revision: str = "main"
    reranker_model_id: str = "Qwen/Qwen3-Reranker-0.6B"
    reranker_revision: str = "main"
    embedding_dim: int = Field(default=1024, gt=0)
    judge_model_id: str = "gemini-3.5-flash-lite"

    # Index artifact.
    index_repo_id: str = "MrXanter/rag-showoff-index"
    index_version: str = "v1"

    # Qdrant.
    qdrant_collection: str = "rag_showoff"

    # Retrieval.
    top_k_dense: int = Field(default=20, gt=0)
    top_k_sparse: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_top_n: int = Field(default=20, gt=0)
    top_k_final: int = Field(default=5, gt=0)
    refusal_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Generation.
    max_new_tokens: int = Field(default=400, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Paths.
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    parsed_dir: Path = Path("data/parsed")
    reports_dir: Path = Path("reports")

    # Secrets (from env only; never hardcode).
    hf_token: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()

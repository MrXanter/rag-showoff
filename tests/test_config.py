from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_showoff.config import Settings, get_settings

ENV_VARS = (
    "LLM_ID",
    "LLM_REVISION",
    "EMBEDDING_MODEL_ID",
    "EMBEDDING_REVISION",
    "RERANKER_MODEL_ID",
    "RERANKER_REVISION",
    "JUDGE_MODEL_ID",
    "INDEX_REPO_ID",
    "INDEX_VERSION",
    "QDRANT_COLLECTION",
    "TOP_K_DENSE",
    "TOP_K_SPARSE",
    "RRF_K",
    "RERANK_TOP_N",
    "TOP_K_FINAL",
    "REFUSAL_THRESHOLD",
    "MAX_NEW_TOKENS",
    "TEMPERATURE",
    "DATA_DIR",
    "RAW_DIR",
    "PARSED_DIR",
    "REPORTS_DIR",
    "HF_TOKEN",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
)


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    settings = Settings(_env_file=None)

    assert settings.llm_id == "Qwen/Qwen3.5-9B"
    assert settings.llm_revision == "main"
    assert settings.embedding_model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.reranker_model_id == "Qwen/Qwen3-Reranker-0.6B"
    assert settings.embedding_dim == 1024
    assert settings.judge_model_id == "gemini-3.5-flash-lite"

    assert settings.index_repo_id == "MrXanter/rag-showoff-index"
    assert settings.index_version == "v1"
    assert settings.qdrant_collection == "rag_showoff"

    assert settings.top_k_dense == 20
    assert settings.top_k_sparse == 20
    assert settings.rrf_k == 60
    assert settings.rerank_top_n == 20
    assert settings.top_k_final == 5
    assert settings.refusal_threshold == 0.5

    assert settings.max_new_tokens == 400
    assert settings.temperature == 0.0

    assert settings.data_dir == Path("data")
    assert settings.raw_dir == Path("data/raw")
    assert settings.parsed_dir == Path("data/parsed")
    assert settings.reports_dir == Path("reports")

    assert settings.hf_token is None
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("LLM_ID", "Qwen/Qwen3.5-4B")
    monkeypatch.setenv("LLM_REVISION", "abc123")
    monkeypatch.setenv("TOP_K_DENSE", "10")
    monkeypatch.setenv("TOP_K_SPARSE", "15")
    monkeypatch.setenv("RRF_K", "30")
    monkeypatch.setenv("RERANK_TOP_N", "12")
    monkeypatch.setenv("TOP_K_FINAL", "4")
    monkeypatch.setenv("REFUSAL_THRESHOLD", "0.35")
    monkeypatch.setenv("MAX_NEW_TOKENS", "256")
    monkeypatch.setenv("TEMPERATURE", "0.2")
    monkeypatch.setenv("DATA_DIR", "/tmp/rag-data")

    settings = Settings(_env_file=None)

    assert settings.llm_id == "Qwen/Qwen3.5-4B"
    assert settings.llm_revision == "abc123"
    assert settings.top_k_dense == 10
    assert settings.top_k_sparse == 15
    assert settings.rrf_k == 30
    assert settings.rerank_top_n == 12
    assert settings.top_k_final == 4
    assert settings.refusal_threshold == 0.35
    assert settings.max_new_tokens == 256
    assert settings.temperature == 0.2
    assert settings.data_dir == Path("/tmp/rag-data")


def test_secrets_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini_test_key")
    monkeypatch.setenv("GROQ_API_KEY", "groq_test_key")

    settings = Settings(_env_file=None)

    assert settings.hf_token is not None
    assert settings.hf_token.get_secret_value() == "hf_test_token"
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "gemini_test_key"
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "groq_test_key"

    rendered = f"{settings!r} {settings}"
    assert "hf_test_token" not in rendered
    assert "gemini_test_key" not in rendered
    assert "groq_test_key" not in rendered


def test_invalid_values_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("REFUSAL_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    _clean_env(monkeypatch)
    monkeypatch.setenv("TOP_K_FINAL", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()

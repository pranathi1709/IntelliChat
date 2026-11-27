"""Application configuration.

Values are read from environment variables (optionally loaded from a local
``.env`` file via python-dotenv) and validated with Pydantic. Secrets are kept
in ``SecretStr`` so they are never printed in logs or reprs.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EffortLevel = Literal["", "low", "medium", "high", "xhigh", "max"]


class Settings(BaseModel):
    """Validated runtime settings for IntelliChat."""

    # --- Which chat model backend to use --------------------------------
    # "claude" = Anthropic Claude API (paid, best quality)
    # "ollama" = free open-source models running locally via Ollama
    llm_provider: Literal["claude", "ollama"] = "claude"

    # --- Ollama (free, local) -------------------------------------------
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    # Local models on a CPU can be slow; allow long generations.
    ollama_timeout_seconds: float = Field(default=300.0, gt=0)
    # Context window in tokens. Ollama's default is too small for RAG prompts.
    ollama_num_ctx: int = Field(default=8192, ge=2048, le=131072)
    # How long Ollama keeps the model in memory after a request (avoids slow reloads).
    ollama_keep_alive: str = "30m"

    # --- Claude ---------------------------------------------------------
    anthropic_api_key: Optional[SecretStr] = None
    claude_model: str = "claude-sonnet-5-5"
    claude_max_tokens: int = Field(default=8000, ge=256, le=64000)
    # Effort for the main answers; "" means "do not send the parameter"
    # (useful for older models that do not support it).
    claude_effort: EffortLevel = "medium"
    # Effort for helper calls (query rewriting, verification).
    claude_helper_effort: EffortLevel = "low"
    # Server-side refusal fallback (beta). Automatically disabled for a
    # request if the configured model rejects it.
    enable_refusal_fallback: bool = True
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)

    # --- Conversation memory -------------------------------------------
    history_max_messages: int = Field(default=20, ge=2, le=200)

    # --- Embeddings / chunking -----------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=200, ge=0)

    # --- Retrieval ------------------------------------------------------
    semantic_top_k: int = Field(default=10, ge=1, le=100)
    keyword_top_k: int = Field(default=10, ge=1, le=100)
    final_top_k: int = Field(default=6, ge=1, le=50)
    per_document_top_k: int = Field(default=4, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1)
    # Summaries read excerpts spread across the whole document instead of search hits.
    summary_chunks_per_document: int = Field(default=8, ge=2, le=40)
    summary_max_chunks: int = Field(default=16, ge=2, le=80)
    # Semantic hits below this cosine similarity are treated as irrelevant.
    min_semantic_score: float = Field(default=0.2, ge=-1.0, le=1.0)
    enable_verification: bool = True

    # --- Uploads --------------------------------------------------------
    max_upload_mb: int = Field(default=25, ge=1, le=200)
    max_pdf_pages: int = Field(default=500, ge=1, le=5000)
    max_documents_per_session: int = Field(default=20, ge=1, le=200)

    # --- Paths ----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    vector_db_dir: Path = PROJECT_ROOT / "vector_db"
    database_path: Path = PROJECT_ROOT / "data" / "intellichat.db"
    prompts_dir: Path = PROJECT_ROOT / "prompts"

    log_level: str = "INFO"

    # --- Accounts ---------------------------------------------------------
    # When true, people must sign up / log in; each account has private chats and documents.
    auth_enabled: bool = True
    login_session_days: int = Field(default=7, ge=1, le=90)
    max_login_attempts: int = Field(default=5, ge=3, le=20)
    lockout_minutes: int = Field(default=5, ge=1, le=120)
    # Optional name for the home-screen greeting ("Good afternoon, Priya").
    user_display_name: str = ""

    @field_validator("anthropic_api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value):
        if value is None:
            return None
        text = str(value.get_secret_value() if isinstance(value, SecretStr) else value).strip()
        if not text or text in {"your_api_key_here", "sk-ant-..."}:
            return None
        return text

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalise_provider(cls, value):
        return (str(value or "claude")).strip().lower()

    @field_validator("claude_model")
    @classmethod
    def _model_not_placeholder(cls, value: str) -> str:
        value = (value or "").strip()
        if not value or value == "your_supported_claude_model_id":
            return "claude-sonnet-5-5"
        return value

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def has_api_key(self) -> bool:
        return self.anthropic_api_key is not None

    @property
    def model_name(self) -> str:
        return self.ollama_model if self.llm_provider == "ollama" else self.claude_model

    @property
    def provider_label(self) -> str:
        return "Ollama (local, free)" if self.llm_provider == "ollama" else "Anthropic Claude"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.upload_dir, self.vector_db_dir, self.database_path.parent):
            Path(path).mkdir(parents=True, exist_ok=True)


_ENV_MAP = {
    "LLM_PROVIDER": "llm_provider",
    "OLLAMA_BASE_URL": "ollama_base_url",
    "OLLAMA_MODEL": "ollama_model",
    "OLLAMA_TIMEOUT_SECONDS": "ollama_timeout_seconds",
    "OLLAMA_NUM_CTX": "ollama_num_ctx",
    "OLLAMA_KEEP_ALIVE": "ollama_keep_alive",
    "ANTHROPIC_API_KEY": "anthropic_api_key",
    "CLAUDE_MODEL": "claude_model",
    "CLAUDE_MAX_TOKENS": "claude_max_tokens",
    "CLAUDE_EFFORT": "claude_effort",
    "CLAUDE_HELPER_EFFORT": "claude_helper_effort",
    "ENABLE_REFUSAL_FALLBACK": "enable_refusal_fallback",
    "REQUEST_TIMEOUT_SECONDS": "request_timeout_seconds",
    "MAX_RETRIES": "max_retries",
    "HISTORY_MAX_MESSAGES": "history_max_messages",
    "EMBEDDING_MODEL": "embedding_model",
    "CHUNK_SIZE": "chunk_size",
    "CHUNK_OVERLAP": "chunk_overlap",
    "SEMANTIC_TOP_K": "semantic_top_k",
    "KEYWORD_TOP_K": "keyword_top_k",
    "FINAL_TOP_K": "final_top_k",
    "PER_DOCUMENT_TOP_K": "per_document_top_k",
    "RRF_K": "rrf_k",
    "SUMMARY_CHUNKS_PER_DOCUMENT": "summary_chunks_per_document",
    "SUMMARY_MAX_CHUNKS": "summary_max_chunks",
    "MIN_SEMANTIC_SCORE": "min_semantic_score",
    "ENABLE_VERIFICATION": "enable_verification",
    "MAX_UPLOAD_MB": "max_upload_mb",
    "MAX_PDF_PAGES": "max_pdf_pages",
    "MAX_DOCUMENTS_PER_SESSION": "max_documents_per_session",
    "DATA_DIR": "data_dir",
    "UPLOAD_DIR": "upload_dir",
    "VECTOR_DB_DIR": "vector_db_dir",
    "DATABASE_PATH": "database_path",
    "LOG_LEVEL": "log_level",
    "AUTH_ENABLED": "auth_enabled",
    "LOGIN_SESSION_DAYS": "login_session_days",
    "MAX_LOGIN_ATTEMPTS": "max_login_attempts",
    "LOCKOUT_MINUTES": "lockout_minutes",
    "USER_DISPLAY_NAME": "user_display_name",
}


def load_settings(env_file: Optional[Path] = None, **overrides) -> Settings:
    """Build a ``Settings`` object from the environment plus explicit overrides."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    values = {}
    for env_name, field_name in _ENV_MAP.items():
        raw = os.getenv(env_name)
        if raw is not None and raw != "":
            values[field_name] = raw
        elif env_name in ("CLAUDE_EFFORT", "CLAUDE_HELPER_EFFORT") and raw == "":
            values[field_name] = ""
    values.update(overrides)
    return Settings(**values)


def _env_file_mtime() -> float:
    env_path = PROJECT_ROOT / ".env"
    return env_path.stat().st_mtime if env_path.exists() else 0.0


@lru_cache(maxsize=4)
def _cached_settings(env_mtime: float) -> Settings:
    # .env values take precedence on reload so edits apply without restarting.
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    settings = load_settings()
    settings.ensure_directories()
    return settings


def get_settings() -> Settings:
    """Application-wide settings, re-read automatically whenever .env is saved."""
    return _cached_settings(_env_file_mtime())

"""Application settings loaded from environment."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Global configuration for the RAG pipeline."""

    model_config = SettingsConfigDict(env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5


def get_settings() -> Settings:
    """Return a Settings instance built from the environment."""
    return Settings()

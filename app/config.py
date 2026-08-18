"""
FinGraph — Multi-Agent Financial Research & Quantitative Intelligence Platform

Centralized configuration using Pydantic Settings.
Loads from .env file and provides typed access to all config values.
"""

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic import Field


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # ── LLM Configuration ──────────────────────────────────────────────
    google_api_key: str = Field(default="", description="Google Gemini API key")
    openai_api_key: str = Field(default="", description="OpenAI API key (optional)")

    llm_model: str = Field(default="gemini-1.5-pro", description="LLM model name")
    llm_temperature: float = Field(default=0.1, description="LLM temperature")
    llm_max_tokens: int = Field(default=4096, description="Max output tokens")

    # ── Embedding Configuration ────────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace embedding model name",
    )

    # ── SEC EDGAR ──────────────────────────────────────────────────────
    sec_user_agent: str = Field(
        default="FinGraph research@example.com",
        description="User-Agent for SEC EDGAR requests",
    )

    # ── Application Settings ──────────────────────────────────────────
    fastapi_host: str = Field(default="0.0.0.0")
    fastapi_port: int = Field(default=8000)
    streamlit_port: int = Field(default=8501)

    # ── Financial Parameters ──────────────────────────────────────────
    risk_free_rate: float = Field(
        default=0.043,
        description="Annual risk-free rate for Sharpe/Sortino calculations",
    )
    max_evidence_iterations: int = Field(
        default=3,
        description="Max feedback loop iterations for evidence checking",
    )
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")

    # ── Derived Paths ─────────────────────────────────────────────────
    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def filings_dir(self) -> Path:
        path = self.data_dir / "filings"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_dir(self) -> Path:
        path = self.data_dir / "cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def chroma_dir(self) -> Path:
        path = PROJECT_ROOT / "chroma_db"
        path.mkdir(parents=True, exist_ok=True)
        return path

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings (singleton)."""
    return Settings()


def get_llm():
    """Initialize and return the configured LLM instance."""
    settings = get_settings()

    if "gemini" in settings.llm_model.lower():
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
        )
    else:
        from langchain_community.chat_models import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

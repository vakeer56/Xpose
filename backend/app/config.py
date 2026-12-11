"""Application configuration, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "Xpose"
    log_level: str = "INFO"

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "xpose"
    mongo_timeout_ms: int = 2000

    # LLM (provider-agnostic; "mock" needs no API key)
    llm_provider: Literal["mock", "openai_compatible"] = "mock"
    llm_model: str = "mock-1"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0

    # Data
    data_dir: Path = REPO_ROOT / "data"

    # Watcher loop
    watcher_enabled: bool = True
    watcher_poll_interval_s: float = Field(default=1.0, gt=0.0)
    watcher_batch_size: int = Field(default=50, ge=1)

    # Triage scoring (see app/triage.py)
    triage_threshold: float = Field(default=0.38, ge=0.0, le=1.0)
    triage_weight_source: float = Field(default=0.35, ge=0.0)
    triage_weight_media: float = Field(default=0.40, ge=0.0)
    triage_weight_virality: float = Field(default=0.25, ge=0.0)
    triage_safeguard_knee: float = Field(default=0.50, ge=0.0, lt=1.0)
    triage_safeguard_slope: float = Field(default=1.30, ge=0.0)
    triage_burst_window_s: float = Field(default=30.0, ge=0.0)
    triage_burst_gap_s: float = Field(default=2.5, ge=0.0)
    triage_dimension_cap: float = Field(default=0.08, ge=0.0, le=0.25)
    triage_caption_urgency_cap: float = Field(default=0.10, ge=0.0, le=0.25)


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Simulator configuration, kept separate from app/ so agent code never sees manifest paths."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import REPO_ROOT


class SimSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "xpose"
    mongo_timeout_ms: int = 2000

    sim_manifest: Path = REPO_ROOT / "data" / "manifest.csv"
    sim_feed_dir: Path = REPO_ROOT / "data" / "feed"
    sim_interval_s: float = Field(default=3.0, ge=0.0)
    sim_seed: int | None = 42
    sim_account_pool: int = Field(default=150, ge=1)
    sim_campaign_copies: int = Field(default=4, ge=2)
    sim_campaign_burst_s: float = Field(default=1.0, ge=0.0)


@lru_cache
def get_sim_settings() -> SimSettings:
    return SimSettings()

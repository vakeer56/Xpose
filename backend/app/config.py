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

    # Forensic tools (Phase 3)
    classifier_provider: Literal["mock", "huggingface"] = "mock"
    classifier_model: str = "mock-pixel-v1"
    classifier_video_frames: int = Field(default=3, ge=1, le=16)

    provenance_window_hours: float = Field(default=168.0, gt=0.0)
    provenance_max_candidates: int = Field(default=100, ge=1, le=1000)
    provenance_duplicate_max_dist: int = Field(default=2, ge=0, le=7)
    provenance_edited_max_dist: int = Field(default=7, ge=1, le=7)
    provenance_young_account_days: int = Field(default=14, ge=0)
    provenance_min_young_accounts: int = Field(default=3, ge=2)

    trusted_facts_path: Path = REPO_ROOT / "data" / "trusted_facts.json"

    # LLM orchestrator (Phase 4)
    orchestrator_enabled: bool = True
    orchestrator_poll_interval_s: float = Field(default=1.0, gt=0.0)
    orchestrator_batch_size: int = Field(default=20, ge=1)
    # Default 3 (< 4 total tools) so the step cap can genuinely bind on multi-signal posts
    orchestrator_max_steps: int = Field(default=3, ge=1, le=10)
    orchestrator_confidence_threshold: float = Field(default=0.82, gt=0.0, le=1.0)
    orchestrator_claim_timeout_s: float = Field(default=120.0, gt=0.0)

    # Verdict engine & calibration (Phase 5 Part A)
    calibration_path: Path = REPO_ROOT / "data" / "calibration.json"
    verdict_abstain_low: float = Field(default=0.38, ge=0.0, le=0.5)
    verdict_abstain_high: float = Field(default=0.58, ge=0.5, le=1.0)
    verdict_min_effective_weight: float = Field(default=0.35, ge=0.0)
    verdict_cap_drop_penalty: float = Field(default=0.82, gt=0.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()

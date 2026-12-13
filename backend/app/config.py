"""Application configuration, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App & API (Phase 6)
    app_name: str = "Xpose"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
    sse_poll_interval_s: float = Field(default=0.75, gt=0.05, le=30.0)
    sse_heartbeat_s: float = Field(default=5.0, gt=0.2, le=60.0)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_and_validate_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            raw = value.strip()
            if raw.startswith("["):
                import json

                parsed = json.loads(raw)
                items = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                items = [part.strip() for part in raw.split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set)):
            items = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError("cors_origins must be a list of origin URLs or comma-separated string")
        if "*" in items:
            raise ValueError("Wildcard '*' is not permitted in cors_origins")
        return items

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
    # Phase 8 prep: pin a specific tool_weights version for evaluation runs (None = latest)
    tool_weights_version: int | None = Field(default=None, ge=1)

    # Reviewer-in-the-loop weight updates (Phase 7)
    review_weight_step: float = Field(default=0.10, gt=0.0, le=0.5)
    review_weight_min: float = Field(default=0.25, gt=0.0, le=1.0)
    review_weight_max: float = Field(default=2.0, ge=1.0, le=5.0)
    review_neutral_band: float = Field(default=0.08, ge=0.0, lt=0.4)

    # Adversarial self-check & perturbation robustness test (Phase 5 Part B)
    self_check_enabled: bool = True
    self_check_jpeg_quality: int = Field(default=65, ge=10, le=95)
    self_check_resize_scale: float = Field(default=0.75, gt=0.1, le=1.0)
    self_check_crop_fraction: float = Field(default=0.88, gt=0.2, le=1.0)
    self_check_fragile_penalty: float = Field(default=0.15, ge=0.0, le=0.5)
    self_check_uncorroborated_clf_discount: float = Field(default=0.78, gt=0.0, le=1.0)

    # Coordinated campaign detection (Phase 5 Part B)
    campaign_enabled: bool = True
    campaign_window_minutes: float = Field(default=60.0, gt=0.0)
    campaign_min_accounts: int = Field(default=3, ge=2)
    campaign_min_young_accounts: int = Field(default=3, ge=2)
    # Simulation-tuned setting: default 1.5s sits between the feed simulator's 1.0s campaign
    # burst cadence (SIM_CAMPAIGN_BURST_S) and its 3.0s normal stream cadence (SIM_INTERVAL_S).
    # Real deployments should tune this threshold to observed organic platform inter-arrival traffic.
    campaign_burst_max_median_gap_s: float = Field(default=1.5, ge=0.0)
    campaign_coordination_logit_boost: float = Field(default=0.55, ge=0.0)

    # Deterministic, explainable harm-potential keyword rules for priority_score (no LLM call)
    harm_keywords_civic: tuple[str, ...] = (
        "election", "polling", "ballot", "voting", "parliament", "minister", "official", "precinct",
    )
    harm_keywords_emergency: tuple[str, ...] = (
        "flood", "flooding", "dam", "collapsed", "burst", "evacuate", "evacuation",
        "explosion", "derailment", "tunnel collapse", "fire", "riot", "stampede",
    )
    harm_keywords_financial: tuple[str, ...] = (
        "central bank", "reserve bank", "withdrawals", "froze", "frozen", "deposits",
        "seizing", "bank holiday", "interest rate",
    )
    harm_keywords_health: tuple[str, ...] = (
        "tap water", "drinking water", "water supply", "poisoned", "toxic", "boil order",
        "arsenic", "contaminated", "outbreak",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()

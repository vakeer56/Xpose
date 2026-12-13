"""Pydantic schemas for every agent-side MongoDB collection, plus shared contracts.

NOTE: evaluation labels are defined under backend/eval/ only. Agent code must
never import or query them (enforced by tests/test_isolation.py).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class _Doc(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


# ---------------------------------------------------------------- enums
class PlatformType(StrEnum):
    SOCIAL = "social"
    MESSAGING = "messaging"
    VIDEO = "video"


class MediaType(StrEnum):
    IMAGE = "image"
    VIDEO = "video"
    TEXT = "text"


class PipelineStatus(StrEnum):
    NEW = "NEW"
    TRIAGED_SAFE = "TRIAGED_SAFE"
    INVESTIGATING = "INVESTIGATING"
    COMPLETED = "COMPLETED"


class VerdictLabel(StrEnum):
    AUTHENTIC = "AUTHENTIC"
    MANIPULATED = "MANIPULATED"
    AI_GENERATED = "AI_GENERATED"
    MISLEADING_CONTEXT = "MISLEADING_CONTEXT"
    UNCERTAIN = "UNCERTAIN"


class HumanReviewState(StrEnum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    OVERRIDDEN = "OVERRIDDEN"


class ReviewAction(StrEnum):
    CONFIRM = "confirm"
    OVERRIDE = "override"


class ProvenanceRelation(StrEnum):
    DUPLICATE = "duplicate"
    EDITED_COPY = "edited_copy"


# ---------------------------------------------------------------- collections
class Post(_Doc):
    """``posts`` collection."""

    post_id: str = Field(default_factory=new_id)
    platform_type: PlatformType
    author_handle: str
    author_followers: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    caption: str = ""
    media_path: str | None = None
    media_type: MediaType
    engagement_count: int = Field(default=0, ge=0)
    ingested_at: datetime = Field(default_factory=utcnow)
    pipeline_status: PipelineStatus = PipelineStatus.NEW
    triage_score: float | None = Field(default=None, ge=0.0, le=1.0)


class AgentLog(_Doc):
    """``agent_logs`` collection: one row per orchestrator step."""

    log_id: str = Field(default_factory=new_id)
    post_id: str
    step_sequence: int = Field(ge=0)
    tool_name: str
    tool_input: dict[str, Any] = Field(default_factory=dict)
    tool_output: dict[str, Any] = Field(default_factory=dict)
    agent_reasoning: str = ""
    executed_at: datetime = Field(default_factory=utcnow)


class Evidence(_Doc):
    tool: str
    finding: str
    weight: float = Field(ge=0.0)
    note: str = ""


class VariantCheck(_Doc):
    """Classifier outcome on a single in-memory perturbed media variant."""

    variant: str
    classifier_score: float = Field(ge=0.0, le=1.0)
    resulting_label: VerdictLabel
    flipped: bool = False


class SelfCheckInfo(_Doc):
    """Adversarial self-check details embedded in ``Verdict`` and ``VerdictContract``."""

    ran_perturbation_test: bool = False
    skipped_reason: str | None = None
    baseline_label: VerdictLabel | None = None
    baseline_classifier_score: float | None = Field(default=None, ge=0.0, le=1.0)
    variants: list[VariantCheck] = Field(default_factory=list)
    flipped_variants: list[str] = Field(default_factory=list)
    confidence_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)


class Verdict(_Doc):
    """``verdicts`` collection (post_id is unique)."""

    verdict_id: str = Field(default_factory=new_id)
    post_id: str
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    priority_score: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence: list[Evidence] = Field(default_factory=list)
    abstained: bool = False
    fragile: bool = False
    self_check: SelfCheckInfo = Field(default_factory=SelfCheckInfo)
    counterfactual: str = ""
    human_review_state: HumanReviewState = HumanReviewState.PENDING
    decided_at: datetime = Field(default_factory=utcnow)

    def to_contract(self) -> "VerdictContract":
        return VerdictContract(
            post_id=self.post_id,
            label=self.label,
            confidence=self.confidence,
            priority=self.priority_score,
            summary=self.summary,
            evidence=self.evidence,
            abstained=self.abstained,
            fragile=self.fragile,
            self_check=self.self_check,
            counterfactual=self.counterfactual,
        )


class Review(_Doc):
    """``reviews`` collection: human confirm/override actions."""

    review_id: str = Field(default_factory=new_id)
    verdict_id: str
    action: ReviewAction
    new_label: VerdictLabel | None = None
    original_label: VerdictLabel | None = None
    original_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str = ""
    timestamp: datetime = Field(default_factory=utcnow)


class ProvenanceEdge(_Doc):
    """``provenance_edges`` collection."""

    source_post: str
    target_post: str
    hash_distance: int = Field(ge=0)
    relation: ProvenanceRelation
    first_seen: datetime = Field(default_factory=utcnow)


class ToolWeight(_Doc):
    """``tool_weights`` collection: versioned fusion weights per tool."""

    tool: str
    weight: float = Field(ge=0.0)
    version: int = Field(ge=1)
    created_at: datetime = Field(default_factory=utcnow)
    reason: str = ""


class CampaignAlert(_Doc):
    """``campaigns`` collection: one alert per coordinated cluster, anchored to earliest post."""

    cluster_id: str = Field(default_factory=new_id)
    anchor_post_id: str
    post_ids: list[str] = Field(default_factory=list)
    author_handles: list[str] = Field(default_factory=list)
    platform_types: list[PlatformType] = Field(default_factory=list)
    young_account_count: int = Field(default=0, ge=0)
    median_gap_s: float | None = Field(default=None, ge=0.0)
    verdict_labels: dict[str, VerdictLabel] = Field(default_factory=dict)
    severity: Literal["low", "medium", "high"] = "medium"
    coordination_reason: str = ""
    first_seen: datetime = Field(default_factory=utcnow)
    last_seen: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


# ---------------------------------------------------------------- contracts
class ToolResult(_Doc):
    """Common return type for every forensic tool: ``run(post) -> ToolResult``."""

    score: float = Field(ge=0.0, le=1.0, description="0 = looks authentic, 1 = looks fake")
    finding: str
    reliability: float = Field(ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class VerdictContract(_Doc):
    """Public verdict shape exposed by the API (see PROJECT_BRIEF)."""

    post_id: str
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    priority: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence: list[Evidence] = Field(default_factory=list)
    abstained: bool = False
    fragile: bool = False
    self_check: SelfCheckInfo = Field(default_factory=SelfCheckInfo)
    counterfactual: str = ""


class HealthResponse(BaseModel):
    status: str
    db: str
    llm_provider: str

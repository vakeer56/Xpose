"""Read-only REST API and Server-Sent Events (SSE) live stream for the Xpose dashboard.

Security & isolation guarantees:
* Never queries evaluation collections or exposes internal filesystem paths.
* Serves post media exclusively through ``GET /api/media/{post_id}`` after verifying the
  resolved file resides inside ``<data_dir>/feed``.
* Filters out orchestrator lease placeholder rows (``tool_name == "__claim__"``) and strips
  internal claim-lock fields from every REST response and SSE event.
* Emits full snapshot-compatible DTO payloads on ``GET /api/stream`` so clients can upsert
  every entity by stable ID without duplicates.
* Phase 6 is strictly read-only: ``human_review_state`` is exposed for display only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import re
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app import reviews as reviews_service
from app.config import REPO_ROOT, Settings, get_settings
from app.db import Collections
from app.models import (
    AgentLog,
    CampaignAlert,
    Evidence,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    ProvenanceEdge,
    ProvenanceRelation,
    ReviewAction,
    SelfCheckInfo,
    Verdict,
    VerdictLabel,
    utcnow,
)

log = logging.getLogger("xpose.api")

router = APIRouter(prefix="/api", tags=["api"])

CLAIM_PLACEHOLDER_TOOL = "__claim__"

_INTERNAL_LOG_KEYS: frozenset[str] = frozenset(
    {
        "claim_token",
        "claim_state",
        "claimed_at",
        "completed_at",
        "claiming",
        "recovered_stale_claim",
        "media_path",
    }
)

# Matches Unix root filesystem paths (excluding relative /api/... URLs) and Windows drive paths
_ABS_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s'\"=:(,\[]))"
    r"(?:/(?:home|tmp|var|usr|etc|opt|root|mnt|srv|private|Users|Volumes)/[^\s'\"<>)\],]+|"
    r"[A-Za-z]:\\[^\s'\"<>)\],]+)"
)

_NON_AUTHENTIC_LABELS: frozenset[VerdictLabel] = frozenset(
    {
        VerdictLabel.AI_GENERATED,
        VerdictLabel.MANIPULATED,
        VerdictLabel.MISLEADING_CONTEXT,
    }
)

_SEVERITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}


# ---------------------------------------------------------------- public DTOs
class _PublicDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VerdictSummary(_PublicDTO):
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    priority_score: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    fragile: bool = False
    human_review_state: HumanReviewState = HumanReviewState.PENDING


class PublicPost(_PublicDTO):
    post_id: str
    platform_type: PlatformType
    author_handle: str
    author_followers: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    caption: str = ""
    media_type: MediaType
    has_media: bool = False
    media_url: str | None = None
    engagement_count: int = Field(default=0, ge=0)
    ingested_at: datetime
    pipeline_status: PipelineStatus
    triage_score: float | None = Field(default=None, ge=0.0, le=1.0)
    verdict_summary: VerdictSummary | None = None


class PublicAgentLog(_PublicDTO):
    log_id: str
    post_id: str
    step_sequence: int = Field(ge=0)
    tool_name: str
    tool_input: dict[str, Any] = Field(default_factory=dict)
    tool_output: dict[str, Any] = Field(default_factory=dict)
    agent_reasoning: str = ""
    executed_at: datetime


class PublicVerdict(_PublicDTO):
    """Snapshot-compatible verdict & reviewer-queue item (extends VerdictContract with review state)."""

    verdict_id: str
    post_id: str
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    priority: float = Field(ge=0.0, le=1.0)
    priority_score: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence: list[Evidence] = Field(default_factory=list)
    abstained: bool = False
    fragile: bool = False
    self_check: SelfCheckInfo = Field(default_factory=SelfCheckInfo)
    counterfactual: str = ""
    human_review_state: HumanReviewState = HumanReviewState.PENDING
    decided_at: datetime
    post: PublicPost | None = None


class PublicCampaign(_PublicDTO):
    cluster_id: str
    anchor_post_id: str
    post_ids: list[str] = Field(default_factory=list)
    author_handles: list[str] = Field(default_factory=list)
    platform_types: list[PlatformType] = Field(default_factory=list)
    young_account_count: int = Field(default=0, ge=0)
    median_gap_s: float | None = Field(default=None, ge=0.0)
    verdict_labels: dict[str, VerdictLabel] = Field(default_factory=dict)
    severity: Literal["low", "medium", "high"] = "medium"
    coordination_reason: str = ""
    first_seen: datetime
    last_seen: datetime
    updated_at: datetime


class PublicProvenanceEdge(_PublicDTO):
    source_post: str
    target_post: str
    hash_distance: int = Field(ge=0)
    relation: ProvenanceRelation
    first_seen: datetime


class ProvenanceNode(_PublicDTO):
    post_id: str
    platform_type: PlatformType
    author_handle: str
    account_age_days: int = Field(ge=0)
    caption: str = ""
    media_type: MediaType
    has_media: bool = False
    media_url: str | None = None
    ingested_at: datetime
    pipeline_status: PipelineStatus
    verdict_label: VerdictLabel | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    abstained: bool = False


class ProvenanceGraphResponse(_PublicDTO):
    nodes: list[ProvenanceNode] = Field(default_factory=list)
    edges: list[PublicProvenanceEdge] = Field(default_factory=list)


class PostDetailResponse(_PublicDTO):
    post: PublicPost
    verdict: PublicVerdict | None = None
    logs: list[PublicAgentLog] = Field(default_factory=list)
    provenance_edges: list[PublicProvenanceEdge] = Field(default_factory=list)


class DashboardStats(_PublicDTO):
    total_posts: int = 0
    new_count: int = 0
    triaged_safe_count: int = 0
    investigating_count: int = 0
    completed_count: int = 0
    flagged_count: int = 0
    uncertain_count: int = 0
    authentic_count: int = 0
    fragile_count: int = 0
    active_campaigns: int = 0
    verdict_counts: dict[str, int] = Field(default_factory=dict)


class ReviewRequest(_PublicDTO):
    action: ReviewAction
    new_label: VerdictLabel | None = None
    note: str = ""


class PublicReview(_PublicDTO):
    review_id: str
    verdict_id: str
    action: ReviewAction
    new_label: VerdictLabel | None = None
    original_label: VerdictLabel | None = None
    original_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str = ""
    timestamp: datetime


class ToolWeightsSnapshotResponse(_PublicDTO):
    active_version: int = Field(ge=1)
    weights: dict[str, float]
    history: list[reviews_service.ToolWeightSnapshot] = Field(default_factory=list)


class ReviewResponse(_PublicDTO):
    review: PublicReview
    verdict: PublicVerdict
    idempotent_replay: bool = False
    version_before: int = Field(ge=1)
    version_after: int = Field(ge=1)
    weights_updated: bool = False
    weight_changes: list[reviews_service.WeightChange] = Field(default_factory=list)
    tool_weights: ToolWeightsSnapshotResponse


# ---------------------------------------------------------------- sanitization helpers
def _scrub_string(value: str, settings: Settings) -> str:
    """Remove any leaked absolute filesystem paths from free-text diagnostic strings."""
    data_root = str(settings.data_dir.resolve())
    repo_root = str(REPO_ROOT.resolve())
    cleaned = value.replace(data_root, "<redacted-dir>").replace(repo_root, "<redacted-dir>")
    return _ABS_PATH_RE.sub("<redacted-path>", cleaned)


def _sanitize_mapping(raw: dict[str, Any], settings: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if key in _INTERNAL_LOG_KEYS:
            continue
        clean_key = "has_media" if key == "has_media_path" else key
        out[clean_key] = _sanitize_value(val, settings)
    return out


def _sanitize_value(val: Any, settings: Settings) -> Any:
    if isinstance(val, dict):
        return _sanitize_mapping(val, settings)
    if isinstance(val, list):
        return [_sanitize_value(item, settings) for item in val]
    if isinstance(val, str):
        return _scrub_string(val, settings)
    return val


def _to_verdict_summary(verdict: Verdict) -> VerdictSummary:
    return VerdictSummary(
        label=verdict.label,
        confidence=verdict.confidence,
        priority_score=verdict.priority_score,
        abstained=verdict.abstained,
        fragile=verdict.fragile,
        human_review_state=verdict.human_review_state,
    )


def to_public_post(post: Post, verdict: Verdict | None = None) -> PublicPost:
    has_media = bool(post.media_path) and post.media_type is not MediaType.TEXT
    return PublicPost(
        post_id=post.post_id,
        platform_type=post.platform_type,
        author_handle=post.author_handle,
        author_followers=post.author_followers,
        account_age_days=post.account_age_days,
        caption=post.caption,
        media_type=post.media_type,
        has_media=has_media,
        media_url=f"/api/media/{post.post_id}" if has_media else None,
        engagement_count=post.engagement_count,
        ingested_at=post.ingested_at,
        pipeline_status=post.pipeline_status,
        triage_score=post.triage_score,
        verdict_summary=_to_verdict_summary(verdict) if verdict is not None else None,
    )


def to_public_log(log_row: AgentLog, settings: Settings) -> PublicAgentLog | None:
    if log_row.tool_name == CLAIM_PLACEHOLDER_TOOL:
        return None
    return PublicAgentLog(
        log_id=log_row.log_id,
        post_id=log_row.post_id,
        step_sequence=log_row.step_sequence,
        tool_name=log_row.tool_name,
        tool_input=_sanitize_mapping(log_row.tool_input, settings),
        tool_output=_sanitize_mapping(log_row.tool_output, settings),
        agent_reasoning=_scrub_string(log_row.agent_reasoning, settings),
        executed_at=log_row.executed_at,
    )


def to_public_verdict(
    verdict: Verdict,
    post: Post | None = None,
    *,
    settings: Settings,
) -> PublicVerdict:
    clean_evidence = [
        Evidence(
            tool=ev.tool,
            finding=_scrub_string(ev.finding, settings),
            weight=ev.weight,
            note=_scrub_string(ev.note, settings),
        )
        for ev in verdict.evidence
    ]
    clean_self_check = verdict.self_check.model_copy(
        update={
            "notes": [_scrub_string(n, settings) for n in verdict.self_check.notes],
        }
    )
    return PublicVerdict(
        verdict_id=verdict.verdict_id,
        post_id=verdict.post_id,
        label=verdict.label,
        confidence=verdict.confidence,
        priority=verdict.priority_score,
        priority_score=verdict.priority_score,
        summary=_scrub_string(verdict.summary, settings),
        evidence=clean_evidence,
        abstained=verdict.abstained,
        fragile=verdict.fragile,
        self_check=clean_self_check,
        counterfactual=_scrub_string(verdict.counterfactual, settings),
        human_review_state=verdict.human_review_state,
        decided_at=verdict.decided_at,
        post=to_public_post(post, verdict) if post is not None else None,
    )


def to_public_campaign(alert: CampaignAlert, settings: Settings) -> PublicCampaign:
    return PublicCampaign(
        cluster_id=alert.cluster_id,
        anchor_post_id=alert.anchor_post_id,
        post_ids=list(alert.post_ids),
        author_handles=list(alert.author_handles),
        platform_types=list(alert.platform_types),
        young_account_count=alert.young_account_count,
        median_gap_s=alert.median_gap_s,
        verdict_labels=dict(alert.verdict_labels),
        severity=alert.severity,
        coordination_reason=_scrub_string(alert.coordination_reason, settings),
        first_seen=alert.first_seen,
        last_seen=alert.last_seen,
        updated_at=alert.updated_at,
    )


def to_public_edge(edge: ProvenanceEdge) -> PublicProvenanceEdge:
    return PublicProvenanceEdge(
        source_post=edge.source_post,
        target_post=edge.target_post,
        hash_distance=edge.hash_distance,
        relation=edge.relation,
        first_seen=edge.first_seen,
    )


def _queue_rank_key(item: PublicVerdict) -> tuple[int, float, float]:
    if item.label in _NON_AUTHENTIC_LABELS:
        tier = 0
    elif item.label is VerdictLabel.UNCERTAIN:
        tier = 1
    else:
        tier = 2
    return (tier, -item.priority_score, -item.decided_at.timestamp())


def _resolve_safe_feed_file(media_path: str | None, settings: Settings) -> Path | None:
    """Resolve ``media_path`` and verify it sits strictly within ``<data_dir>/feed``."""
    if not media_path:
        return None
    feed_root = (settings.data_dir / "feed").resolve()
    raw = Path(media_path)
    try:
        candidate = raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()
    except OSError:
        return None
    if not candidate.is_relative_to(feed_root):
        return None
    if not candidate.is_file():
        return None
    return candidate


async def _load_verdicts_by_post_ids(
    target_db: AsyncDatabase,
    post_ids: list[str],
) -> dict[str, Verdict]:
    if not post_ids:
        return {}
    docs = await target_db[Collections.VERDICTS].find(
        {"post_id": {"$in": post_ids}},
        {"_id": 0},
    ).to_list(length=len(post_ids))
    return {doc["post_id"]: Verdict.model_validate(doc) for doc in docs}


async def _load_posts_by_ids(
    target_db: AsyncDatabase,
    post_ids: list[str],
) -> dict[str, Post]:
    if not post_ids:
        return {}
    docs = await target_db[Collections.POSTS].find(
        {"post_id": {"$in": post_ids}},
        {"_id": 0},
    ).to_list(length=len(post_ids))
    return {doc["post_id"]: Post.model_validate(doc) for doc in docs}


# ---------------------------------------------------------------- REST endpoints
@router.get("/stats", response_model=DashboardStats)
async def get_stats() -> DashboardStats:
    s = get_settings()
    target_db = appdb.get_db(s)

    total_posts = await target_db[Collections.POSTS].count_documents({})
    new_count = await target_db[Collections.POSTS].count_documents(
        {"pipeline_status": PipelineStatus.NEW.value}
    )
    triaged_safe = await target_db[Collections.POSTS].count_documents(
        {"pipeline_status": PipelineStatus.TRIAGED_SAFE.value}
    )
    investigating = await target_db[Collections.POSTS].count_documents(
        {"pipeline_status": PipelineStatus.INVESTIGATING.value}
    )
    completed = await target_db[Collections.POSTS].count_documents(
        {"pipeline_status": PipelineStatus.COMPLETED.value}
    )
    active_campaigns = await target_db[Collections.CAMPAIGNS].count_documents({})
    fragile_count = await target_db[Collections.VERDICTS].count_documents({"fragile": True})

    verdict_counts: dict[str, int] = {}
    for label in VerdictLabel:
        verdict_counts[label.value] = await target_db[Collections.VERDICTS].count_documents(
            {"label": label.value}
        )

    flagged_count = sum(verdict_counts.get(lbl.value, 0) for lbl in _NON_AUTHENTIC_LABELS)
    uncertain_count = verdict_counts.get(VerdictLabel.UNCERTAIN.value, 0)
    authentic_count = verdict_counts.get(VerdictLabel.AUTHENTIC.value, 0)

    return DashboardStats(
        total_posts=total_posts,
        new_count=new_count,
        triaged_safe_count=triaged_safe,
        investigating_count=investigating,
        completed_count=completed,
        flagged_count=flagged_count,
        uncertain_count=uncertain_count,
        authentic_count=authentic_count,
        fragile_count=fragile_count,
        active_campaigns=active_campaigns,
        verdict_counts=verdict_counts,
    )


@router.get("/posts", response_model=list[PublicPost])
async def list_posts(
    status: PipelineStatus | None = Query(default=None),
    platform: PlatformType | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=250),
) -> list[PublicPost]:
    s = get_settings()
    target_db = appdb.get_db(s)
    query: dict[str, Any] = {}
    if status is not None:
        query["pipeline_status"] = status.value
    if platform is not None:
        query["platform_type"] = platform.value

    raw_docs = (
        await target_db[Collections.POSTS]
        .find(query, {"_id": 0})
        .sort([("ingested_at", DESCENDING)])
        .limit(limit)
        .to_list(length=limit)
    )
    posts = [Post.model_validate(d) for d in raw_docs]
    verdicts_by_id = await _load_verdicts_by_post_ids(
        target_db, [p.post_id for p in posts]
    )
    return [to_public_post(p, verdicts_by_id.get(p.post_id)) for p in posts]


@router.get("/posts/{post_id}", response_model=PostDetailResponse)
async def get_post_detail(post_id: str) -> PostDetailResponse:
    s = get_settings()
    target_db = appdb.get_db(s)

    post_doc = await target_db[Collections.POSTS].find_one({"post_id": post_id}, {"_id": 0})
    if post_doc is None:
        raise HTTPException(status_code=404, detail="Post not found")
    post = Post.model_validate(post_doc)

    verdict_doc = await target_db[Collections.VERDICTS].find_one({"post_id": post_id}, {"_id": 0})
    verdict = Verdict.model_validate(verdict_doc) if verdict_doc else None

    raw_logs = (
        await target_db[Collections.AGENT_LOGS]
        .find(
            {"post_id": post_id, "tool_name": {"$ne": CLAIM_PLACEHOLDER_TOOL}},
            {"_id": 0},
        )
        .sort([("step_sequence", ASCENDING)])
        .to_list(length=100)
    )
    public_logs = [
        pub
        for doc in raw_logs
        if (pub := to_public_log(AgentLog.model_validate(doc), s)) is not None
    ]

    raw_edges = (
        await target_db[Collections.PROVENANCE_EDGES]
        .find(
            {"$or": [{"source_post": post_id}, {"target_post": post_id}]},
            {"_id": 0},
        )
        .sort([("first_seen", ASCENDING)])
        .to_list(length=100)
    )
    edges = [to_public_edge(ProvenanceEdge.model_validate(d)) for d in raw_edges]

    return PostDetailResponse(
        post=to_public_post(post, verdict),
        verdict=to_public_verdict(verdict, post, settings=s) if verdict else None,
        logs=public_logs,
        provenance_edges=edges,
    )


@router.get("/media/{post_id}")
async def get_post_media(post_id: str) -> FileResponse:
    s = get_settings()
    target_db = appdb.get_db(s)

    post_doc = await target_db[Collections.POSTS].find_one({"post_id": post_id}, {"_id": 0})
    if post_doc is None:
        raise HTTPException(status_code=404, detail="Post not found")
    post = Post.model_validate(post_doc)
    if post.media_type is MediaType.TEXT:
        raise HTTPException(status_code=404, detail="Text post has no media")

    safe_file = _resolve_safe_feed_file(post.media_path, s)
    if safe_file is None:
        raise HTTPException(status_code=404, detail="Media file unavailable")

    guessed_mime, _ = mimetypes.guess_type(safe_file.name)
    return FileResponse(
        path=safe_file,
        media_type=guessed_mime or "application/octet-stream",
        filename=safe_file.name,
    )


@router.get("/logs", response_model=list[PublicAgentLog])
async def list_logs(
    post_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
) -> list[PublicAgentLog]:
    s = get_settings()
    target_db = appdb.get_db(s)

    query: dict[str, Any] = {"tool_name": {"$ne": CLAIM_PLACEHOLDER_TOOL}}
    sort_spec: list[tuple[str, int]]
    if post_id is not None:
        query["post_id"] = post_id
        sort_spec = [("step_sequence", ASCENDING)]
    else:
        sort_spec = [("executed_at", DESCENDING), ("step_sequence", DESCENDING)]

    raw_docs = (
        await target_db[Collections.AGENT_LOGS]
        .find(query, {"_id": 0})
        .sort(sort_spec)
        .limit(limit)
        .to_list(length=limit)
    )
    out: list[PublicAgentLog] = []
    for doc in raw_docs:
        pub = to_public_log(AgentLog.model_validate(doc), s)
        if pub is not None:
            out.append(pub)
    return out


@router.get("/queue", response_model=list[PublicVerdict])
async def list_reviewer_queue(
    review_state: HumanReviewState | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=250),
) -> list[PublicVerdict]:
    """Ranked reviewer queue: non-authentic verdicts first, ordered by priority_score descending."""
    s = get_settings()
    target_db = appdb.get_db(s)

    query: dict[str, Any] = {}
    if review_state is not None:
        query["human_review_state"] = review_state.value

    # Fetch candidate pool before multi-tier Python ranking so non-authentic verdicts are never
    # crowded out by recent low-priority AUTHENTIC items.
    fetch_cap = min(max(limit * 3, 150), 600)
    raw_docs = (
        await target_db[Collections.VERDICTS]
        .find(query, {"_id": 0})
        .sort([("priority_score", DESCENDING), ("decided_at", DESCENDING)])
        .limit(fetch_cap)
        .to_list(length=fetch_cap)
    )
    verdicts = [Verdict.model_validate(d) for d in raw_docs]
    posts_by_id = await _load_posts_by_ids(target_db, [v.post_id for v in verdicts])

    public_items = [
        to_public_verdict(v, posts_by_id.get(v.post_id), settings=s) for v in verdicts
    ]
    public_items.sort(key=_queue_rank_key)
    return public_items[:limit]


@router.get("/verdicts/{post_id}", response_model=PublicVerdict)
async def get_verdict(post_id: str) -> PublicVerdict:
    s = get_settings()
    target_db = appdb.get_db(s)

    verdict_doc = await target_db[Collections.VERDICTS].find_one({"post_id": post_id}, {"_id": 0})
    if verdict_doc is None:
        raise HTTPException(status_code=404, detail="Verdict not found")
    verdict = Verdict.model_validate(verdict_doc)

    post_doc = await target_db[Collections.POSTS].find_one({"post_id": post_id}, {"_id": 0})
    post = Post.model_validate(post_doc) if post_doc else None
    return to_public_verdict(verdict, post, settings=s)


@router.get("/tool-weights", response_model=ToolWeightsSnapshotResponse)
async def get_tool_weights() -> ToolWeightsSnapshotResponse:
    s = get_settings()
    target_db = appdb.get_db(s)
    active_ver, active_w, history = await reviews_service.list_tool_weight_history(target_db)
    return ToolWeightsSnapshotResponse(
        active_version=active_ver,
        weights=active_w,
        history=history,
    )


@router.post("/verdicts/{verdict_id}/review", response_model=ReviewResponse)
async def review_verdict(verdict_id: str, payload: ReviewRequest) -> ReviewResponse:
    s = get_settings()
    target_db = appdb.get_db(s)
    try:
        outcome = await reviews_service.submit_review(
            verdict_id,
            action=payload.action,
            new_label=payload.new_label,
            note=payload.note,
            db=target_db,
            settings=s,
        )
    except reviews_service.ReviewError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    post_doc = await target_db[Collections.POSTS].find_one(
        {"post_id": outcome.verdict.post_id}, {"_id": 0}
    )
    post = Post.model_validate(post_doc) if post_doc else None
    active_ver, active_w, history = await reviews_service.list_tool_weight_history(target_db)

    return ReviewResponse(
        review=PublicReview(
            review_id=outcome.review.review_id,
            verdict_id=outcome.review.verdict_id,
            action=outcome.review.action,
            new_label=outcome.review.new_label,
            original_label=outcome.review.original_label,
            original_confidence=outcome.review.original_confidence,
            note=_scrub_string(outcome.review.note, s),
            timestamp=outcome.review.timestamp,
        ),
        verdict=to_public_verdict(outcome.verdict, post, settings=s),
        idempotent_replay=outcome.idempotent_replay,
        version_before=outcome.version_before,
        version_after=outcome.version_after,
        weights_updated=outcome.weights_updated,
        weight_changes=outcome.weight_changes,
        tool_weights=ToolWeightsSnapshotResponse(
            active_version=active_ver,
            weights=active_w,
            history=history,
        ),
    )


@router.get("/campaigns", response_model=list[PublicCampaign])
async def list_campaigns(
    limit: int = Query(default=50, ge=1, le=200),
) -> list[PublicCampaign]:
    s = get_settings()
    target_db = appdb.get_db(s)

    raw_docs = (
        await target_db[Collections.CAMPAIGNS]
        .find({}, {"_id": 0})
        .sort([("updated_at", DESCENDING)])
        .limit(limit)
        .to_list(length=limit)
    )
    alerts = [to_public_campaign(CampaignAlert.model_validate(d), s) for d in raw_docs]
    alerts.sort(
        key=lambda c: (_SEVERITY_RANK.get(c.severity, 9), -c.last_seen.timestamp())
    )
    return alerts


@router.get("/provenance", response_model=ProvenanceGraphResponse)
async def get_provenance_graph(
    post_id: str | None = Query(default=None),
    limit: int = Query(default=150, ge=1, le=400),
) -> ProvenanceGraphResponse:
    """Provenance lineage graph. Node verdict labels come strictly from ``verdicts``."""
    s = get_settings()
    target_db = appdb.get_db(s)

    query: dict[str, Any] = {}
    if post_id is not None:
        query = {"$or": [{"source_post": post_id}, {"target_post": post_id}]}

    raw_edges = (
        await target_db[Collections.PROVENANCE_EDGES]
        .find(query, {"_id": 0})
        .sort([("first_seen", DESCENDING)])
        .limit(limit)
        .to_list(length=limit)
    )
    edges = [to_public_edge(ProvenanceEdge.model_validate(d)) for d in raw_edges]

    node_ids: set[str] = set()
    for e in edges:
        node_ids.add(e.source_post)
        node_ids.add(e.target_post)
    if post_id is not None:
        node_ids.add(post_id)

    if not node_ids:
        return ProvenanceGraphResponse(nodes=[], edges=[])

    ordered_ids = sorted(node_ids)
    posts_by_id = await _load_posts_by_ids(target_db, ordered_ids)
    verdicts_by_id = await _load_verdicts_by_post_ids(target_db, ordered_ids)

    nodes: list[ProvenanceNode] = []
    for pid in ordered_ids:
        post = posts_by_id.get(pid)
        if post is None:
            continue
        verdict = verdicts_by_id.get(pid)
        has_media = bool(post.media_path) and post.media_type is not MediaType.TEXT
        nodes.append(
            ProvenanceNode(
                post_id=post.post_id,
                platform_type=post.platform_type,
                author_handle=post.author_handle,
                account_age_days=post.account_age_days,
                caption=post.caption,
                media_type=post.media_type,
                has_media=has_media,
                media_url=f"/api/media/{post.post_id}" if has_media else None,
                ingested_at=post.ingested_at,
                pipeline_status=post.pipeline_status,
                verdict_label=verdict.label if verdict is not None else None,
                confidence=verdict.confidence if verdict is not None else None,
                abstained=verdict.abstained if verdict is not None else False,
            )
        )
    nodes.sort(key=lambda n: n.ingested_at)
    return ProvenanceGraphResponse(nodes=nodes, edges=edges)


# ---------------------------------------------------------------- SSE live stream
def _format_sse(event: str, payload: dict[str, Any], event_id: int | None = None) -> str:
    data = json.dumps(payload, separators=(",", ":"))
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {data}")
    return "\n".join(lines) + "\n\n"


def _payload_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


async def _collect_snapshot_batches(
    target_db: AsyncDatabase,
    settings: Settings,
    *,
    batch_limit: int = 200,
) -> tuple[
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
]:
    """Fetch bounded recent documents and convert them to snapshot-compatible sanitized dicts."""
    raw_posts = (
        await target_db[Collections.POSTS]
        .find({}, {"_id": 0})
        .sort([("ingested_at", DESCENDING)])
        .limit(batch_limit)
        .to_list(length=batch_limit)
    )
    posts = [Post.model_validate(d) for d in reversed(raw_posts)]
    posts_by_id = {p.post_id: p for p in posts}

    raw_verdicts = (
        await target_db[Collections.VERDICTS]
        .find({}, {"_id": 0})
        .sort([("decided_at", DESCENDING)])
        .limit(batch_limit)
        .to_list(length=batch_limit)
    )
    verdicts = [Verdict.model_validate(d) for d in reversed(raw_verdicts)]
    verdicts_by_post = {v.post_id: v for v in verdicts}

    missing_post_ids = [v.post_id for v in verdicts if v.post_id not in posts_by_id]
    if missing_post_ids:
        posts_by_id.update(await _load_posts_by_ids(target_db, missing_post_ids))

    post_items: list[tuple[str, dict[str, Any]]] = []
    for p in posts:
        dto = to_public_post(p, verdicts_by_post.get(p.post_id))
        post_items.append((p.post_id, dto.model_dump(mode="json")))

    raw_logs = (
        await target_db[Collections.AGENT_LOGS]
        .find({"tool_name": {"$ne": CLAIM_PLACEHOLDER_TOOL}}, {"_id": 0})
        .sort([("executed_at", DESCENDING), ("step_sequence", DESCENDING)])
        .limit(batch_limit)
        .to_list(length=batch_limit)
    )
    log_items: list[tuple[str, dict[str, Any]]] = []
    for doc in reversed(raw_logs):
        pub_log = to_public_log(AgentLog.model_validate(doc), settings)
        if pub_log is None:
            continue
        key = f"{pub_log.post_id}:{pub_log.step_sequence}"
        log_items.append((key, pub_log.model_dump(mode="json")))

    verdict_items: list[tuple[str, dict[str, Any]]] = []
    for v in verdicts:
        pub_v = to_public_verdict(v, posts_by_id.get(v.post_id), settings=settings)
        verdict_items.append((v.post_id, pub_v.model_dump(mode="json")))

    raw_campaigns = (
        await target_db[Collections.CAMPAIGNS]
        .find({}, {"_id": 0})
        .sort([("updated_at", DESCENDING)])
        .limit(batch_limit)
        .to_list(length=batch_limit)
    )
    campaign_items: list[tuple[str, dict[str, Any]]] = []
    for doc in reversed(raw_campaigns):
        pub_c = to_public_campaign(CampaignAlert.model_validate(doc), settings)
        campaign_items.append((pub_c.anchor_post_id, pub_c.model_dump(mode="json")))

    raw_edges = (
        await target_db[Collections.PROVENANCE_EDGES]
        .find({}, {"_id": 0})
        .sort([("first_seen", DESCENDING)])
        .limit(batch_limit)
        .to_list(length=batch_limit)
    )
    edge_items: list[tuple[str, dict[str, Any]]] = []
    for doc in reversed(raw_edges):
        pub_e = to_public_edge(ProvenanceEdge.model_validate(doc))
        edge_key = f"{pub_e.source_post}->{pub_e.target_post}"
        edge_items.append((edge_key, pub_e.model_dump(mode="json")))

    active_ver, active_w, history = await reviews_service.list_tool_weight_history(target_db)
    tw_snapshot = ToolWeightsSnapshotResponse(
        active_version=active_ver,
        weights=active_w,
        history=history,
    ).model_dump(mode="json")
    weight_items: list[tuple[str, dict[str, Any]]] = [("active", tw_snapshot)]

    return post_items, log_items, verdict_items, campaign_items, edge_items, weight_items


async def iter_sse_events(
    *,
    request: Request | None = None,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    replay: bool = False,
    max_polls: int | None = None,
) -> AsyncIterator[str]:
    """Incremental MongoDB-backed SSE generator emitting snapshot-compatible JSON events."""
    s = settings or get_settings()
    target_db = db if db is not None else appdb.get_db(s)

    seen_posts: dict[str, str] = {}
    seen_logs: dict[str, str] = {}
    seen_verdicts: dict[str, str] = {}
    seen_campaigns: dict[str, str] = {}
    seen_edges: dict[str, str] = {}
    seen_weights: dict[str, str] = {}

    seq_id = 0
    polls = 0
    last_heartbeat = 0.0
    loop = asyncio.get_running_loop()

    # Baseline seed when replay=False so only mutations after connect are streamed
    if not replay:
        try:
            p_b, l_b, v_b, c_b, e_b, w_b = await _collect_snapshot_batches(target_db, s)
            seen_posts.update({k: _payload_digest(v) for k, v in p_b})
            seen_logs.update({k: _payload_digest(v) for k, v in l_b})
            seen_verdicts.update({k: _payload_digest(v) for k, v in v_b})
            seen_campaigns.update({k: _payload_digest(v) for k, v in c_b})
            seen_edges.update({k: _payload_digest(v) for k, v in e_b})
            seen_weights.update({k: _payload_digest(v) for k, v in w_b})
            seq_id += 1
            last_heartbeat = loop.time()
            yield _format_sse(
                "heartbeat",
                {"status": "connected", "db": "ok", "ts": utcnow().isoformat()},
                event_id=seq_id,
            )
        except Exception as exc:  # noqa: BLE001 - stream reports degraded DB instead of crashing
            log.warning("SSE baseline query failed: %s", exc)
            seq_id += 1
            last_heartbeat = loop.time()
            yield _format_sse(
                "heartbeat",
                {"status": "degraded", "db": "unavailable", "ts": utcnow().isoformat()},
                event_id=seq_id,
            )

    while True:
        if request is not None and await request.is_disconnected():
            break

        if max_polls is not None and polls >= max_polls:
            break

        if polls > 0 or not replay:
            await asyncio.sleep(s.sse_poll_interval_s)

        if request is not None and await request.is_disconnected():
            break

        polls += 1
        emitted_in_cycle = 0
        try:
            p_b, l_b, v_b, c_b, e_b, w_b = await _collect_snapshot_batches(target_db, s)
            streams: tuple[tuple[str, dict[str, str], list[tuple[str, dict[str, Any]]]], ...] = (
                ("post", seen_posts, p_b),
                ("agent_log", seen_logs, l_b),
                ("verdict", seen_verdicts, v_b),
                ("campaign", seen_campaigns, c_b),
                ("provenance_edge", seen_edges, e_b),
                ("tool_weights", seen_weights, w_b),
            )
            for event_name, seen_map, batch in streams:
                for item_key, payload in batch:
                    digest = _payload_digest(payload)
                    if seen_map.get(item_key) == digest:
                        continue
                    seen_map[item_key] = digest
                    seq_id += 1
                    emitted_in_cycle += 1
                    yield _format_sse(event_name, payload, event_id=seq_id)

            now_mono = loop.time()
            if emitted_in_cycle == 0 and (now_mono - last_heartbeat) >= s.sse_heartbeat_s:
                seq_id += 1
                last_heartbeat = now_mono
                yield _format_sse(
                    "heartbeat",
                    {"status": "ok", "db": "ok", "ts": utcnow().isoformat()},
                    event_id=seq_id,
                )
        except Exception as exc:  # noqa: BLE001 - report DB outage cleanly to client
            log.warning("SSE poll failed: %s", exc)
            seq_id += 1
            last_heartbeat = loop.time()
            yield _format_sse(
                "heartbeat",
                {"status": "degraded", "db": "unavailable", "ts": utcnow().isoformat()},
                event_id=seq_id,
            )

        if max_polls is not None and polls >= max_polls:
            break


@router.get("/stream")
async def stream_events(
    request: Request,
    replay: bool = Query(default=False),
    max_polls: int | None = Query(default=None, ge=1, le=50),
) -> StreamingResponse:
    s = get_settings()
    generator = iter_sse_events(
        request=request,
        settings=s,
        replay=replay,
        max_polls=max_polls,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

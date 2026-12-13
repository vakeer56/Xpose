"""Verdict engine (Phase 5 Parts A & B): fusion, calibration, self-check, and persistence.

Hard rules:
* Never imports or queries evaluation label tables or feed-generator modules.
* Loads Platt logistic calibration parameters at runtime from ``settings.calibration_path``
  (written offline on the dev split by the evaluation calibration script), falling back
  cleanly to sensible defaults when the calibration file is absent.
* Combines executed ``tool_results`` weighted by ``tool_weight * reliability`` using the
  latest versioned weights from ``tool_weights`` (recording the weight version map in
  ``agent_logs`` and ``Evidence.note``).
* Adversarial self-check:
  1. Structural skeptic checks (spoofable-EXIF-only ``AUTHENTIC`` abstention with no bonus
     tool call so ``ORCHESTRATOR_MAX_STEPS`` stays a hard cap; borderline uncorroborated
     single-classifier discount; optional bounded LLM devil's-advocate note in live mode).
  2. In-memory media perturbation test (JPEG recompression, resize, center crop) across
     images and sampled video frames: if any variant flips the verdict label, keeps the
     baseline label, sets ``fragile=True``, applies ``self_check_fragile_penalty``, and
     records every variant in ``verdict.self_check``. Perturbed media never touches ``data/``,
     ``media_fingerprints``, ``provenance_edges``, or ``campaigns``.
* Campaign safety rule: pure duplicate account-coordination signals never flip an
  ``AUTHENTIC`` verdict into a non-authentic one, and only upgrade ``UNCERTAIN`` when the
  post's own intrinsic tool evidence already leans non-authentic.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image
from pydantic import BaseModel, Field
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.config import Settings, get_settings
from app.db import DEFAULT_INITIAL_TOOL_WEIGHTS, Collections
from app.llm import LLMProvider, Message, get_llm
from app.models import (
    AgentLog,
    Evidence,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    SelfCheckInfo,
    ToolResult,
    VariantCheck,
    Verdict,
    VerdictLabel,
)
from app.tools._media import extract_video_frames, load_rgb_image
from app.tools.classifier import ClassifierBackend, get_classifier
from app.triage import TriageConfig, score_virality

log = logging.getLogger("xpose.verdict")

EDIT_MARKER_TYPES: frozenset[str] = frozenset({
    "ai_composite_edit",
    "composite_edit",
    "editor_software",
    "editor_and_timestamp_contradiction",
    "timestamp_contradiction",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "our", "out", "all", "just",
    "photo", "image", "video", "post", "look", "see", "check", "forwarding",
})


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _substantive_word_count(caption: str) -> int:
    tokens = _WORD_RE.findall((caption or "").lower())
    return sum(1 for w in tokens if len(w) >= 3 and w not in _STOPWORDS)


def _phrase_hit(phrase: str, text_low: str) -> bool:
    p = re.escape(phrase.strip().lower())
    return bool(re.search(rf"(?<![a-z0-9]){p}(?![a-z0-9])", text_low))


# ---------------------------------------------------------------- confidence interface
class ConfidenceEstimate(BaseModel):
    """Calibrated confidence snapshot consumed by orchestrator loop control."""

    confidence: float = Field(ge=0.0, le=1.0)
    direction: Literal["fake", "authentic", "undecided"] = "undecided"
    p_non_authentic: float = Field(default=0.5, ge=0.0, le=1.0)
    fake_mass: float = Field(default=0.0, ge=0.0, le=1.0)
    authentic_mass: float = Field(default=0.0, ge=0.0, le=1.0)
    note: str = ""


class ConfidenceEstimator(Protocol):
    def estimate(
        self,
        post: Post,
        tool_results: Mapping[str, ToolResult],
    ) -> ConfidenceEstimate: ...


# ---------------------------------------------------------------- calibration & weights
class CalibrationParams(BaseModel):
    """Runtime logistic calibration parameters: ``P(non-authentic) = sigmoid(slope * z + intercept)``."""

    version: str = "default-v1"
    fitted: bool = False
    slope: float = Field(default=1.0, gt=0.0)
    intercept: float = 0.0
    logit_gain: float = Field(default=0.85, gt=0.0)
    score_clip_low: float = Field(default=0.13, gt=0.0, lt=0.5)
    score_clip_high: float = Field(default=0.87, gt=0.5, lt=1.0)
    neutral_deadzone: float = Field(default=0.04, ge=0.0, lt=0.2)
    abstain_low: float | None = Field(default=None, ge=0.0, le=0.5)
    abstain_high: float | None = Field(default=None, ge=0.5, le=1.0)
    dev_sample_count: int = 0
    fallback_reason: str | None = None


_CALIBRATION_CACHE: dict[tuple[str, int], CalibrationParams] = {}


def load_calibration(path: Path | None) -> CalibrationParams:
    """Load calibration JSON if present (cached by mtime); return defaults when missing."""
    if path is None:
        return CalibrationParams()
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
    except OSError:
        return CalibrationParams()

    cache_key = (str(resolved), stat.st_mtime_ns)
    cached = _CALIBRATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        params = CalibrationParams.model_validate(raw)
    except (OSError, ValueError) as exc:
        log.warning("Failed to parse calibration file %s (%s); using defaults", resolved, exc)
        return CalibrationParams()

    _CALIBRATION_CACHE.clear()
    _CALIBRATION_CACHE[cache_key] = params
    return params


@dataclass(frozen=True)
class ActiveToolWeights:
    weights: dict[str, float]
    versions: dict[str, int]


def default_active_tool_weights() -> ActiveToolWeights:
    return ActiveToolWeights(
        weights=dict(DEFAULT_INITIAL_TOOL_WEIGHTS),
        versions={k: 1 for k in DEFAULT_INITIAL_TOOL_WEIGHTS},
    )


async def load_active_tool_weights(
    db: AsyncDatabase | None = None,
    *,
    version: int | None = None,
    settings: Settings | None = None,
) -> ActiveToolWeights:
    """Load the active (or pinned) weight snapshot per tool from ``tool_weights``."""
    weights = dict(DEFAULT_INITIAL_TOOL_WEIGHTS)
    versions = {k: 1 for k in DEFAULT_INITIAL_TOOL_WEIGHTS}
    if db is None:
        return ActiveToolWeights(weights=weights, versions=versions)

    pinned_version = version if version is not None else (settings.tool_weights_version if settings else None)
    query: dict[str, Any] = {"version": pinned_version} if pinned_version is not None else {}

    docs = await db[Collections.TOOL_WEIGHTS].find(query, {"_id": 0}).to_list(length=None)
    best_by_tool: dict[str, tuple[int, float]] = {}
    for d in docs:
        tool_name = str(d.get("tool") or "")
        if not tool_name:
            continue
        ver = int(d.get("version", 1))
        w = float(d.get("weight", 1.0))
        prev = best_by_tool.get(tool_name)
        if prev is None or ver >= prev[0]:
            best_by_tool[tool_name] = (ver, w)

    for tool_name, (ver, w) in best_by_tool.items():
        weights[tool_name] = max(0.0, w)
        versions[tool_name] = ver
    return ActiveToolWeights(weights=weights, versions=versions)


# ---------------------------------------------------------------- core fusion math
@dataclass
class FusionAnalysis:
    intrinsic_logit: float
    coordination_logit: float
    raw_logit: float
    penalized_logit: float
    calibrated_logit: float
    p_non_authentic: float
    total_effective_weight: float
    directional_weight: float
    visual_fake_logit: float
    visual_auth_logit: float
    context_fake_logit: float
    unresolved_visual_conflict: bool
    unchecked_substantive_caption: bool
    spoofable_exif_only_authentic: bool
    has_synthetic_marker: bool
    has_edit_marker: bool
    has_edited_copy: bool
    has_context_falsehood: bool
    camera_exif_present: bool
    marker_type: str | None
    structural_notes: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


def fuse_tool_results(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    *,
    skipped_tools: Mapping[str, str] | None = None,
    cap_dropped_tools: Sequence[str] = (),
    tool_weights: ActiveToolWeights | None = None,
    calibration: CalibrationParams | None = None,
    settings: Settings | None = None,
    extra_coordination_logit: float = 0.0,
    extra_evidence: Sequence[Evidence] = (),
    apply_structural_self_check: bool = True,
) -> FusionAnalysis:
    """Reliability-weighted fusion over executed tools (skipped tools are not run)."""
    del skipped_tools
    s = settings or get_settings()
    tw = tool_weights or default_active_tool_weights()
    cal = calibration or load_calibration(s.calibration_path)

    meta = tool_results.get("metadata")
    meta_active = meta if (meta is not None and meta.reliability > 0.0) else None
    prov = tool_results.get("provenance")
    prov_active = prov if (prov is not None and prov.reliability > 0.0) else None
    clf = tool_results.get("classifier")
    clf_active = clf if (clf is not None and clf.reliability > 0.0) else None
    claim = tool_results.get("claim_check")
    claim_active = claim if (claim is not None and claim.reliability > 0.0) else None

    marker_type = (
        str(meta_active.details["marker_type"])
        if (meta_active and meta_active.details.get("marker_type"))
        else None
    )
    camera_exif_present = bool(meta_active and meta_active.details.get("camera_exif_present"))
    has_synthetic_marker = marker_type == "synthetic_ai"
    has_edit_marker = marker_type in EDIT_MARKER_TYPES
    has_edited_copy = bool(
        prov_active and int(prov_active.details.get("edited_copy_count", 0)) >= 1
    )
    has_caption_conflict = bool(
        prov_active and prov_active.details.get("conflicting_caption_posts")
    )
    has_claim_contradiction = bool(
        claim_active
        and (
            claim_active.details.get("match_status") == "contradicts"
            or claim_active.score >= 0.75
        )
    )
    has_claim_support = bool(
        claim_active
        and (
            claim_active.details.get("match_status") == "supports"
            or claim_active.score < 0.35
        )
    )
    has_context_falsehood = has_claim_contradiction or has_caption_conflict
    has_localized_edit = has_edit_marker or has_edited_copy

    evidence: list[Evidence] = []
    intrinsic_z = 0.0
    coordination_z = max(0.0, extra_coordination_logit)
    total_eff_w = 0.0
    intrinsic_dir_w = 0.0
    coord_dir_w = 0.0
    visual_fake_logit = 0.0
    visual_auth_logit = 0.0
    context_fake_logit = 0.0
    positive_intrinsic_tools: list[str] = []

    for tool_name, res in tool_results.items():
        w = tw.weights.get(tool_name, 1.0)
        ver = tw.versions.get(tool_name, 1)
        eff_w = round(max(0.0, w * res.reliability), 4)
        total_eff_w += eff_w

        note_parts = [
            f"score={res.score:.2f}",
            f"rel={res.reliability:.2f}",
            f"w={w:.2f}(v{ver})",
        ]
        if tool_name == "metadata" and marker_type:
            note_parts.append(f"marker={marker_type}")
            if camera_exif_present:
                note_parts.append("camera_exif=true")
        evidence.append(
            Evidence(
                tool=tool_name,
                finding=res.finding,
                weight=eff_w,
                note=", ".join(note_parts),
            )
        )

        if eff_w <= 0.0 or abs(res.score - 0.50) <= cal.neutral_deadzone:
            continue

        clipped = min(cal.score_clip_high, max(cal.score_clip_low, res.score))
        tool_logit = math.log(clipped / (1.0 - clipped))
        contrib = cal.logit_gain * eff_w * tool_logit

        # Pure duplicate amplification in provenance (no perceptual edit, no caption conflict)
        # is coordination evidence rather than intrinsic media/claim falsification.
        is_pure_duplicate_coordination = bool(
            tool_name == "provenance"
            and contrib > 0
            and not has_edited_copy
            and not has_caption_conflict
        )
        if is_pure_duplicate_coordination:
            coordination_z += contrib
            coord_dir_w += eff_w
            continue

        if tool_name in ("metadata", "classifier") or (
            tool_name == "provenance" and not has_caption_conflict
        ):
            if contrib > 0:
                visual_fake_logit += contrib
            else:
                visual_auth_logit += -contrib
        if tool_name == "claim_check" or (tool_name == "provenance" and has_caption_conflict):
            if contrib > 0:
                context_fake_logit += contrib

        # Domain orthogonality rules:
        if (
            has_context_falsehood
            and tool_name in ("metadata", "classifier", "provenance")
            and contrib < 0
        ):
            continue
        if has_localized_edit and tool_name == "classifier" and contrib < 0:
            continue

        intrinsic_z += contrib
        intrinsic_dir_w += eff_w
        if contrib > 0:
            positive_intrinsic_tools.append(tool_name)

    for extra_ev in extra_evidence:
        evidence.append(extra_ev)

    # Campaign safety rule: coordination can boost non-authentic confidence ONLY when the
    # post's own intrinsic tool evidence already leans non-authentic (intrinsic_z > 0).
    # It can NEVER turn an AUTHENTIC or purely neutral post into a non-authentic verdict.
    if intrinsic_z > 0.0 and coordination_z > 0.0:
        raw_z = intrinsic_z + coordination_z
        directional_w = intrinsic_dir_w + max(coord_dir_w, 0.25)
    else:
        raw_z = intrinsic_z
        directional_w = intrinsic_dir_w

    unresolved_visual_conflict = bool(
        not has_localized_edit
        and not has_context_falsehood
        and visual_fake_logit >= 0.70
        and visual_auth_logit >= 0.70
    )

    structural_notes: list[str] = []
    penalized_z = raw_z

    if (
        not unresolved_visual_conflict
        and not has_localized_edit
        and not has_context_falsehood
        and visual_fake_logit > 0.0
        and visual_auth_logit > 0.0
    ):
        structural_notes.append("mild_visual_tool_disagreement")

    # Structural skeptic check 1: borderline uncorroborated single-classifier flag
    if (
        apply_structural_self_check
        and s.self_check_enabled
        and positive_intrinsic_tools == ["classifier"]
        and coordination_z == 0.0
    ):
        draft_p = _sigmoid(cal.slope * penalized_z + cal.intercept)
        abstain_high = cal.abstain_high if cal.abstain_high is not None else s.verdict_abstain_high
        if abstain_high <= draft_p < 0.68:
            penalized_z *= s.self_check_uncorroborated_clf_discount
            structural_notes.append("uncorroborated_borderline_classifier_discounted")

    # Structural skeptic check 2: spoofable EXIF-only AUTHENTIC when classifier was skipped/dropped
    # (only binds when classifier was explicitly skipped by cap or returned reliability==0 on a visual post)
    classifier_missing_on_visual = bool(
        post.media_type in (MediaType.IMAGE, MediaType.VIDEO)
        and (
            "classifier" in cap_dropped_tools
            or ("classifier" in tool_results and (clf_active is None))
        )
    )
    spoofable_exif_only_authentic = bool(
        apply_structural_self_check
        and s.self_check_enabled
        and penalized_z < 0.0
        and classifier_missing_on_visual
        and not has_claim_support
    )
    if spoofable_exif_only_authentic:
        structural_notes.append("spoofable_exif_only_without_visual_classifier")

    if cap_dropped_tools:
        penalized_z *= s.verdict_cap_drop_penalty ** len(cap_dropped_tools)

    unchecked_substantive_caption = bool(
        "claim_check" in cap_dropped_tools
        and _substantive_word_count(post.caption) >= 4
    )
    if unchecked_substantive_caption and penalized_z < 0:
        penalized_z *= 0.35
        structural_notes.append("unchecked_substantive_caption_dropped_by_cap")

    cal_z = cal.slope * penalized_z + cal.intercept
    p_non_auth = 0.50 if directional_w <= 0.0 else _clamp01(_sigmoid(cal_z))

    for dropped in cap_dropped_tools:
        evidence.append(
            Evidence(
                tool=dropped,
                finding=f"Tool '{dropped}' was skipped because the orchestrator step cap bound.",
                weight=0.0,
                note="dropped_by_cap=true (not run; confidence discounted)",
            )
        )

    return FusionAnalysis(
        intrinsic_logit=round(intrinsic_z, 4),
        coordination_logit=round(coordination_z, 4),
        raw_logit=round(raw_z, 4),
        penalized_logit=round(penalized_z, 4),
        calibrated_logit=round(cal_z, 4),
        p_non_authentic=round(p_non_auth, 4),
        total_effective_weight=round(total_eff_w, 4),
        directional_weight=round(directional_w, 4),
        visual_fake_logit=round(visual_fake_logit, 4),
        visual_auth_logit=round(visual_auth_logit, 4),
        context_fake_logit=round(context_fake_logit, 4),
        unresolved_visual_conflict=unresolved_visual_conflict,
        unchecked_substantive_caption=unchecked_substantive_caption,
        spoofable_exif_only_authentic=spoofable_exif_only_authentic,
        has_synthetic_marker=has_synthetic_marker,
        has_edit_marker=has_edit_marker,
        has_edited_copy=has_edited_copy,
        has_context_falsehood=has_context_falsehood,
        camera_exif_present=camera_exif_present,
        marker_type=marker_type,
        structural_notes=structural_notes,
        evidence=evidence,
    )


class CalibratedConfidenceEstimator:
    """Replaces Phase 4's ``InterimConfidenceEstimator`` using calibrated ``P(non-authentic)``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        calibration: CalibrationParams | None = None,
        tool_weights: ActiveToolWeights | None = None,
    ) -> None:
        self._settings = settings
        self._calibration = calibration
        self._tool_weights = tool_weights

    def estimate(
        self,
        post: Post,
        tool_results: Mapping[str, ToolResult],
    ) -> ConfidenceEstimate:
        s = self._settings or get_settings()
        analysis = fuse_tool_results(
            post,
            tool_results,
            tool_weights=self._tool_weights,
            calibration=self._calibration,
            settings=s,
            apply_structural_self_check=False,
        )
        if analysis.directional_weight <= 0.0 or analysis.unresolved_visual_conflict:
            return ConfidenceEstimate(
                confidence=0.0,
                direction="undecided",
                p_non_authentic=analysis.p_non_authentic,
                fake_mass=_clamp01(
                    _sigmoid(analysis.visual_fake_logit + analysis.context_fake_logit) - 0.5
                )
                * 2.0,
                authentic_mass=_clamp01(_sigmoid(analysis.visual_auth_logit) - 0.5) * 2.0,
                note="no resolved directional signal yet",
            )

        p = analysis.p_non_authentic
        if p > 0.50:
            return ConfidenceEstimate(
                confidence=round(p, 4),
                direction="fake",
                p_non_authentic=p,
                fake_mass=round(p, 4),
                authentic_mass=round(1.0 - p, 4),
                note="calibrated P(non-authentic)",
            )

        auth_conf = 1.0 - p
        note = "calibrated P(authentic)"
        if (post.caption or "").strip() and "claim_check" not in tool_results:
            auth_conf = min(auth_conf, 0.55)
            note = "authentic lean capped until non-empty caption is checked"
        return ConfidenceEstimate(
            confidence=round(auth_conf, 4),
            direction="authentic",
            p_non_authentic=p,
            fake_mass=round(p, 4),
            authentic_mass=round(1.0 - p, 4),
            note=note,
        )


# ---------------------------------------------------------------- priority & harm potential
def compute_harm_potential(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    settings: Settings | None = None,
    *,
    campaign_severity: Literal["low", "medium", "high"] | None = None,
    cross_platform: bool = False,
) -> tuple[float, list[str]]:
    """Deterministic, config-driven harm-potential scorer (no LLM, no evaluation labels)."""
    s = settings or get_settings()
    claim = tool_results.get("claim_check")
    matched_topic = str(claim.details.get("matched_topic") or "") if claim else ""
    text_low = f"{post.caption or ''}\n{matched_topic}".lower()

    categories = {
        "civic": s.harm_keywords_civic,
        "emergency": s.harm_keywords_emergency,
        "financial": s.harm_keywords_financial,
        "health": s.harm_keywords_health,
    }
    hit_cats: list[str] = []
    for cat_name, keywords in categories.items():
        if any(_phrase_hit(kw, text_low) for kw in keywords):
            hit_cats.append(cat_name)

    topic_score = 0.0
    if hit_cats:
        topic_score = min(0.40, 0.30 + 0.10 * (len(hit_cats) - 1))

    if post.media_type is MediaType.VIDEO:
        modality_score = 0.20
    elif post.media_type is MediaType.IMAGE:
        modality_score = 0.12
    else:
        modality_score = 0.05

    if post.platform_type in (PlatformType.MESSAGING, PlatformType.VIDEO):
        modality_score += 0.08

    camp_boost = 0.0
    if campaign_severity == "high":
        camp_boost = 0.32 + (0.05 if cross_platform else 0.0)
    elif campaign_severity == "medium":
        camp_boost = 0.18 + (0.04 if cross_platform else 0.0)
    elif campaign_severity == "low":
        camp_boost = 0.05

    return round(_clamp01(topic_score + modality_score + camp_boost), 4), hit_cats


def compute_priority_score(
    post: Post,
    *,
    label: VerdictLabel,
    confidence: float,
    abstained: bool,
    tool_results: Mapping[str, ToolResult] | None = None,
    settings: Settings | None = None,
    campaign_severity: Literal["low", "medium", "high"] | None = None,
    cross_platform: bool = False,
) -> float:
    """Combine calibrated ``confidence``, deterministic ``harm_potential``, and ``virality``."""
    s = settings or get_settings()
    virality = score_virality(post, TriageConfig.from_settings(s)).score
    harm, _ = compute_harm_potential(
        post,
        tool_results or {},
        s,
        campaign_severity=campaign_severity,
        cross_platform=cross_platform,
    )

    if label is VerdictLabel.AUTHENTIC:
        camp_nudge = 0.06 if campaign_severity is not None else 0.0
        return round(_clamp01(0.10 * (1.0 - confidence) + 0.05 * virality + camp_nudge), 4)

    if abstained or label is VerdictLabel.UNCERTAIN:
        return round(_clamp01(0.20 + 0.40 * harm + 0.30 * virality), 4)

    return round(_clamp01(0.45 * confidence + 0.30 * harm + 0.25 * virality), 4)


# ---------------------------------------------------------------- disambiguation & perturbations
def _disambiguate_non_authentic_label(
    analysis: FusionAnalysis,
    tool_results: Mapping[str, ToolResult],
) -> VerdictLabel:
    clf = tool_results.get("classifier")
    high_synth_clf = bool(clf is not None and clf.reliability > 0.0 and clf.score >= 0.68)

    has_visual_tamper_or_ai = (
        analysis.has_synthetic_marker
        or analysis.has_edit_marker
        or analysis.has_edited_copy
        or high_synth_clf
    )
    if analysis.has_context_falsehood and not has_visual_tamper_or_ai:
        return VerdictLabel.MISLEADING_CONTEXT

    if analysis.camera_exif_present and analysis.has_edit_marker:
        return VerdictLabel.MANIPULATED
    if analysis.camera_exif_present and analysis.has_synthetic_marker and not high_synth_clf:
        return VerdictLabel.MANIPULATED
    if analysis.has_edit_marker and not analysis.has_synthetic_marker:
        return VerdictLabel.MANIPULATED
    if analysis.has_edited_copy and not analysis.has_synthetic_marker:
        return VerdictLabel.MANIPULATED

    if analysis.has_synthetic_marker or high_synth_clf:
        return VerdictLabel.AI_GENERATED

    if analysis.has_context_falsehood:
        return VerdictLabel.MISLEADING_CONTEXT
    if clf is not None and clf.reliability > 0.0 and clf.score > 0.54:
        return VerdictLabel.AI_GENERATED
    return VerdictLabel.MANIPULATED


def _resolve_label_and_confidence(
    analysis: FusionAnalysis,
    tool_results: Mapping[str, ToolResult],
    settings: Settings,
    calibration: CalibrationParams,
) -> tuple[VerdictLabel, bool, float]:
    abstain_low = (
        calibration.abstain_low
        if calibration.abstain_low is not None
        else settings.verdict_abstain_low
    )
    abstain_high = (
        calibration.abstain_high
        if calibration.abstain_high is not None
        else settings.verdict_abstain_high
    )
    p = analysis.p_non_authentic

    insufficient_evidence = analysis.directional_weight < settings.verdict_min_effective_weight
    in_abstain_band = abstain_low < p < abstain_high
    blocked_authentic = p <= abstain_low and (
        analysis.unchecked_substantive_caption or analysis.spoofable_exif_only_authentic
    )

    if (
        insufficient_evidence
        or in_abstain_band
        or analysis.unresolved_visual_conflict
        or blocked_authentic
    ):
        conf = (
            0.0
            if analysis.directional_weight <= 0.0
            else round(min(0.57, max(p, 1.0 - p)), 4)
        )
        return VerdictLabel.UNCERTAIN, True, conf

    if p >= abstain_high:
        label = _disambiguate_non_authentic_label(analysis, tool_results)
        return label, False, round(p, 4)

    return VerdictLabel.AUTHENTIC, False, round(1.0 - p, 4)


def _perturb_jpeg_in_memory(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    try:
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as reloaded:
            return reloaded.convert("RGB").copy()
    finally:
        buf.close()


def _perturb_resize_in_memory(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    nw = max(4, int(round(w * scale)))
    nh = max(4, int(round(h * scale)))
    return img.convert("RGB").resize((nw, nh), resample=Image.Resampling.BILINEAR)


def _perturb_crop_in_memory(img: Image.Image, fraction: float) -> Image.Image:
    w, h = img.size
    cw = max(4, int(round(w * fraction)))
    ch = max(4, int(round(h * fraction)))
    left = max(0, (w - cw) // 2)
    top = max(0, (h - ch) // 2)
    return img.convert("RGB").crop((left, top, left + cw, top + ch))


def _load_media_frames_in_memory(post: Post, settings: Settings) -> list[Image.Image]:
    if post.media_type is MediaType.TEXT or not post.media_path:
        return []
    path = Path(post.media_path)
    if not path.is_file():
        return []
    if post.media_type is MediaType.IMAGE:
        img = load_rgb_image(path)
        return [img] if img is not None else []
    return extract_video_frames(path, max_frames=settings.classifier_video_frames)


def run_perturbation_self_check(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    *,
    baseline_label: VerdictLabel,
    baseline_abstained: bool,
    structural_notes: Sequence[str] = (),
    cap_dropped_tools: Sequence[str] = (),
    tool_weights: ActiveToolWeights | None = None,
    calibration: CalibrationParams | None = None,
    settings: Settings | None = None,
    classifier_backend: ClassifierBackend | None = None,
    extra_coordination_logit: float = 0.0,
) -> SelfCheckInfo:
    """Recompress, resize, and crop media strictly in memory and re-run the classifier.

    Never writes files to ``data/``, never indexes hashes in ``media_fingerprints``,
    never writes ``provenance_edges``, and never triggers campaign detection.
    """
    s = settings or get_settings()
    notes = list(structural_notes)

    if not s.self_check_enabled:
        return SelfCheckInfo(
            ran_perturbation_test=False,
            skipped_reason="self_check_disabled",
            baseline_label=baseline_label,
            notes=notes,
        )

    if baseline_abstained or baseline_label is VerdictLabel.UNCERTAIN:
        return SelfCheckInfo(
            ran_perturbation_test=False,
            skipped_reason="baseline_abstained",
            baseline_label=baseline_label,
            notes=notes,
        )

    if post.media_type is MediaType.TEXT:
        return SelfCheckInfo(
            ran_perturbation_test=False,
            skipped_reason="text_post",
            baseline_label=baseline_label,
            notes=notes,
        )

    base_clf = tool_results.get("classifier")
    if base_clf is None or base_clf.reliability <= 0.0:
        return SelfCheckInfo(
            ran_perturbation_test=False,
            skipped_reason="classifier_not_used",
            baseline_label=baseline_label,
            notes=notes,
        )

    frames = _load_media_frames_in_memory(post, s)
    if not frames:
        return SelfCheckInfo(
            ran_perturbation_test=False,
            skipped_reason="no_decodable_media",
            baseline_label=baseline_label,
            baseline_classifier_score=base_clf.score,
            notes=notes,
        )

    clf = classifier_backend if classifier_backend is not None else get_classifier(s)
    cal = calibration or load_calibration(s.calibration_path)
    tw = tool_weights or default_active_tool_weights()

    jpeg_name = f"jpeg_q{s.self_check_jpeg_quality}"
    resize_name = f"resize_{int(round(s.self_check_resize_scale * 100))}"
    crop_name = f"crop_{int(round(s.self_check_crop_fraction * 100))}"

    variant_specs = [
        (jpeg_name, [_perturb_jpeg_in_memory(f, s.self_check_jpeg_quality) for f in frames]),
        (resize_name, [_perturb_resize_in_memory(f, s.self_check_resize_scale) for f in frames]),
        (crop_name, [_perturb_crop_in_memory(f, s.self_check_crop_fraction) for f in frames]),
    ]

    variant_outcomes: list[VariantCheck] = []
    flipped_names: list[str] = []

    for v_name, p_frames in variant_specs:
        pred = clf.predict(p_frames)
        variant_res = ToolResult(
            score=pred.prob_ai,
            finding=f"Self-check variant {v_name} classifier score={pred.prob_ai:.2f}",
            reliability=pred.reliability,
            details={"variant": v_name},
        )
        mutated_results = dict(tool_results)
        mutated_results["classifier"] = variant_res

        v_analysis = fuse_tool_results(
            post,
            mutated_results,
            cap_dropped_tools=cap_dropped_tools,
            tool_weights=tw,
            calibration=cal,
            settings=s,
            extra_coordination_logit=extra_coordination_logit,
        )
        v_label, _v_abs, _v_conf = _resolve_label_and_confidence(
            v_analysis, mutated_results, s, cal
        )
        flipped = v_label != baseline_label
        if flipped:
            flipped_names.append(v_name)
        variant_outcomes.append(
            VariantCheck(
                variant=v_name,
                classifier_score=pred.prob_ai,
                resulting_label=v_label,
                flipped=flipped,
            )
        )

    penalty = s.self_check_fragile_penalty if flipped_names else 0.0
    if flipped_names:
        notes.append(f"perturbation_flip:{','.join(flipped_names)}")

    return SelfCheckInfo(
        ran_perturbation_test=True,
        skipped_reason=None,
        baseline_label=baseline_label,
        baseline_classifier_score=base_clf.score,
        variants=variant_outcomes,
        flipped_variants=flipped_names,
        confidence_penalty=penalty,
        notes=notes,
    )


async def _optional_llm_devils_advocate_note(
    post: Post,
    label: VerdictLabel,
    confidence: float,
    analysis: FusionAnalysis,
    llm: LLMProvider,
) -> str | None:
    """Optional live-LLM devil's-advocate review note (skipped in mock mode; never flips labels)."""
    if llm.name == "mock":
        return None
    if label is VerdictLabel.UNCERTAIN or confidence >= 0.80:
        return None

    escaped_cap = (
        (post.caption or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")[:300]
    )
    prompt_payload = {
        "draft_direction": "authentic" if label is VerdictLabel.AUTHENTIC else "non_authentic",
        "confidence": confidence,
        "evidence": [
            {"tool": e.tool, "weight": e.weight, "finding": e.finding}
            for e in analysis.evidence
            if e.weight > 0
        ],
    }
    try:
        resp = await llm.complete(
            [
                Message(
                    role="system",
                    content=(
                        "Act as a forensic devil's advocate. Suggest one brief alternative "
                        "benign or adversarial caveat to consider. Never output a verdict label. "
                        'Respond ONLY with JSON: {"caveat": "<short sentence>"}.'
                    ),
                ),
                Message(
                    role="user",
                    content=(
                        f"SUMMARY:\n{json.dumps(prompt_payload)}\n"
                        f"<untrusted_caption>{escaped_cap}</untrusted_caption>"
                    ),
                ),
            ],
            json_mode=True,
        )
    except Exception:  # noqa: BLE001
        return None
    if isinstance(resp.data, dict) and resp.data.get("caveat"):
        return f"llm_caveat:{str(resp.data['caveat']).strip()[:160]}"
    return None


def _build_summary_and_counterfactual(
    label: VerdictLabel,
    confidence: float,
    analysis: FusionAnalysis,
    cap_dropped_tools: Sequence[str],
    fragile: bool,
    flipped_variants: Sequence[str],
) -> tuple[str, str]:
    ranked = sorted(
        [e for e in analysis.evidence if e.weight > 0.0],
        key=lambda e: e.weight,
        reverse=True,
    )
    lead_finding = (
        ranked[0].finding if ranked else "No reliable forensic signals could be extracted."
    )
    second_finding = (
        f" {ranked[1].finding}" if len(ranked) >= 2 and ranked[1].weight >= 0.25 else ""
    )
    cap_note = (
        f" Note: {', '.join(cap_dropped_tools)} was skipped due to the step cap."
        if cap_dropped_tools
        else ""
    )
    fragile_note = (
        f" Warning: visual classification proved fragile under {', '.join(flipped_variants)} perturbation."
        if fragile and flipped_variants
        else ""
    )

    if label is VerdictLabel.AI_GENERATED:
        summary = (
            f"Likely AI-generated media (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{fragile_note}{cap_note}"
        )
        counterfactual = (
            "Verifiable original camera capture provenance (hardware EXIF/C2PA capture signature) "
            "and natural sensor-noise pixel statistics would shift this away from AI_GENERATED."
        )
    elif label is VerdictLabel.MANIPULATED:
        summary = (
            f"Likely edited or manipulated media (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{fragile_note}{cap_note}"
        )
        counterfactual = (
            "An unaltered original capture file with intact camera provenance and no composite-edit, "
            "editor-software, or perceptual-hash modification markers would change this verdict to AUTHENTIC."
        )
    elif label is VerdictLabel.MISLEADING_CONTEXT:
        summary = (
            f"Misleading context on authentic or reused content (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{fragile_note}{cap_note}"
        )
        counterfactual = (
            "Independent corroboration from a trusted record matching the caption's claimed event, "
            "location, and date would overturn this MISLEADING_CONTEXT verdict."
        )
    elif label is VerdictLabel.AUTHENTIC:
        summary = (
            f"Consistent with authentic content (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{fragile_note}"
        )
        counterfactual = (
            "Discovery of synthetic generation artifacts, perceptual-hash tampering against an "
            "earlier source, or a factual contradiction in the caption would raise risk above the review threshold."
        )
    else:
        if analysis.unresolved_visual_conflict:
            reason_clause = (
                "Forensic tools produced conflicting visual signals that require human review."
            )
        elif analysis.spoofable_exif_only_authentic:
            reason_clause = (
                "Camera EXIF was present, but pixel-level visual verification did not run and EXIF alone can be spoofed."
            )
        elif analysis.unchecked_substantive_caption:
            reason_clause = (
                "Visual signals leaned authentic, but caption claim verification was skipped at the step cap."
            )
        elif analysis.directional_weight < 0.35:
            reason_clause = "Available metadata and provenance signals were missing or inconclusive."
        else:
            reason_clause = "Combined forensic score fell inside the uncertainty abstain band."
        summary = f"Uncertain — abstaining for human review. {reason_clause} {lead_finding}".strip()
        counterfactual = (
            "Stronger corroborating evidence—such as intact camera EXIF, high-resolution visual frames, "
            "or a matching entry in the trusted-facts record—would resolve this abstention."
        )

    return summary, counterfactual


def decide_verdict(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    *,
    skipped_tools: Mapping[str, str] | None = None,
    cap_dropped_tools: Sequence[str] = (),
    tool_weights: ActiveToolWeights | None = None,
    calibration: CalibrationParams | None = None,
    settings: Settings | None = None,
    classifier_backend: ClassifierBackend | None = None,
    campaign_severity: Literal["low", "medium", "high"] | None = None,
    cross_platform_campaign: bool = False,
    extra_coordination_logit: float = 0.0,
    extra_evidence: Sequence[Evidence] = (),
) -> tuple[Verdict, FusionAnalysis]:
    """Pure verdict computation including structural self-check, perturbations, and priority."""
    s = settings or get_settings()
    cal = calibration or load_calibration(s.calibration_path)
    tw = tool_weights or default_active_tool_weights()

    analysis = fuse_tool_results(
        post,
        tool_results,
        skipped_tools=skipped_tools,
        cap_dropped_tools=cap_dropped_tools,
        tool_weights=tw,
        calibration=cal,
        settings=s,
        extra_coordination_logit=extra_coordination_logit,
        extra_evidence=extra_evidence,
    )

    label, abstained, confidence = _resolve_label_and_confidence(
        analysis, tool_results, s, cal
    )

    self_check = run_perturbation_self_check(
        post,
        tool_results,
        baseline_label=label,
        baseline_abstained=abstained,
        structural_notes=analysis.structural_notes,
        cap_dropped_tools=cap_dropped_tools,
        tool_weights=tw,
        calibration=cal,
        settings=s,
        classifier_backend=classifier_backend,
        extra_coordination_logit=extra_coordination_logit,
    )

    fragile = bool(self_check.flipped_variants)
    if fragile:
        # Fragile verdict keeps its baseline label and takes the configured confidence penalty
        confidence = round(max(0.05, confidence - self_check.confidence_penalty), 4)

    priority = compute_priority_score(
        post,
        label=label,
        confidence=confidence,
        abstained=abstained,
        tool_results=tool_results,
        settings=s,
        campaign_severity=campaign_severity,
        cross_platform=cross_platform_campaign,
    )
    summary, counterfactual = _build_summary_and_counterfactual(
        label,
        confidence,
        analysis,
        cap_dropped_tools,
        fragile,
        self_check.flipped_variants,
    )

    verdict = Verdict(
        post_id=post.post_id,
        label=label,
        confidence=confidence,
        priority_score=priority,
        summary=summary,
        evidence=analysis.evidence,
        abstained=abstained,
        fragile=fragile,
        self_check=self_check,
        counterfactual=counterfactual,
    )
    return verdict, analysis


# ---------------------------------------------------------------- idempotent persistence
async def _upsert_verdict_doc(target_db: AsyncDatabase, verdict: Verdict) -> Verdict:
    existing_doc = await target_db[Collections.VERDICTS].find_one(
        {"post_id": verdict.post_id}, {"_id": 0}
    )
    if existing_doc is not None and existing_doc.get("human_review_state") != HumanReviewState.PENDING.value:
        # Never overwrite a CONFIRMED or OVERRIDDEN verdict during automated reprocessing
        return Verdict.model_validate(existing_doc)

    raw_doc = verdict.model_dump(mode="json")
    verdict_id_default = raw_doc.pop("verdict_id")
    review_state_default = raw_doc.pop("human_review_state")

    await target_db[Collections.VERDICTS].update_one(
        {"post_id": verdict.post_id},
        {
            "$set": raw_doc,
            "$setOnInsert": {
                "verdict_id": verdict_id_default,
                "human_review_state": review_state_default,
            },
        },
        upsert=True,
    )
    stored_doc = await target_db[Collections.VERDICTS].find_one(
        {"post_id": verdict.post_id}, {"_id": 0}
    )
    return Verdict.model_validate(stored_doc) if stored_doc else verdict


async def decide_and_save(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    *,
    skipped_tools: Mapping[str, str] | None = None,
    cap_dropped_tools: Sequence[str] = (),
    verdict_step_sequence: int | None = None,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    calibration: CalibrationParams | None = None,
    classifier_backend: ClassifierBackend | None = None,
    llm: LLMProvider | None = None,
) -> Verdict:
    """Acyclic 3-stage pipeline: post verdict (+ self-check) -> campaign evaluation -> COMPLETED."""
    from app import campaign as campaign_engine

    s = settings or get_settings()
    target_db = db if db is not None else appdb.get_db(s)
    tw = await load_active_tool_weights(target_db, settings=s)
    cal = calibration or load_calibration(s.calibration_path)
    provider = llm if llm is not None else get_llm(s)

    # Stage 1: Post-level verdict + perturbation self-check + base priority (no campaign circularity)
    verdict, analysis = decide_verdict(
        post,
        tool_results,
        skipped_tools=skipped_tools,
        cap_dropped_tools=cap_dropped_tools,
        tool_weights=tw,
        calibration=cal,
        settings=s,
        classifier_backend=classifier_backend,
    )

    llm_note = await _optional_llm_devils_advocate_note(
        post, verdict.label, verdict.confidence, analysis, provider
    )
    if llm_note:
        verdict.self_check.notes.append(llm_note)

    persisted = await _upsert_verdict_doc(target_db, verdict)

    # Log self_check and verdict steps idempotently when sequence tracking is active
    next_seq = verdict_step_sequence
    if next_seq is not None and s.self_check_enabled:
        sc_log = AgentLog(
            post_id=post.post_id,
            step_sequence=next_seq,
            tool_name="self_check",
            tool_input={
                "jpeg_quality": s.self_check_jpeg_quality,
                "resize_scale": s.self_check_resize_scale,
                "crop_fraction": s.self_check_crop_fraction,
            },
            tool_output={
                "fragile": persisted.fragile,
                **persisted.self_check.model_dump(mode="json"),
            },
            agent_reasoning=(
                f"Perturbation self-check fragile={persisted.fragile} "
                f"(flipped={persisted.self_check.flipped_variants or 'none'})."
                if persisted.self_check.ran_perturbation_test
                else f"Perturbation test skipped ({persisted.self_check.skipped_reason})."
            ),
        )
        sc_doc = sc_log.model_dump(mode="json")
        sc_id = sc_doc.pop("log_id")
        await target_db[Collections.AGENT_LOGS].update_one(
            {"post_id": post.post_id, "step_sequence": next_seq},
            {"$set": sc_doc, "$setOnInsert": {"log_id": sc_id}},
            upsert=True,
        )
        next_seq += 1

    # Stage 2 & 3: Campaign cluster upsert & one-way PENDING member priority/UNCERTAIN promotion
    if s.campaign_enabled:
        updated_current = await campaign_engine.evaluate_and_apply_campaign(
            post,
            persisted,
            current_tool_results=tool_results,
            current_skipped_tools=skipped_tools,
            current_cap_dropped_tools=cap_dropped_tools,
            tool_weights=tw,
            calibration=cal,
            classifier_backend=classifier_backend,
            db=target_db,
            settings=s,
        )
        if updated_current is not None:
            persisted = updated_current

    if next_seq is not None:
        used_tools = sorted({*tool_results.keys(), *(skipped_tools or {}).keys()})
        verdict_log = AgentLog(
            post_id=post.post_id,
            step_sequence=next_seq,
            tool_name="verdict",
            tool_input={
                "executed_tools": list(tool_results.keys()),
                "skipped_tools": dict(skipped_tools or {}),
                "cap_dropped_tools": list(cap_dropped_tools),
            },
            tool_output={
                "verdict_id": persisted.verdict_id,
                "label": persisted.label.value,
                "confidence": persisted.confidence,
                "p_non_authentic": analysis.p_non_authentic,
                "abstained": persisted.abstained,
                "fragile": persisted.fragile,
                "priority_score": persisted.priority_score,
                "tool_weights": {k: tw.weights.get(k, 1.0) for k in used_tools},
                "tool_weight_versions": {k: tw.versions.get(k, 1) for k in used_tools},
                "calibration_version": cal.version,
                "calibration_fitted": cal.fitted,
            },
            agent_reasoning=persisted.summary,
        )
        log_doc = verdict_log.model_dump(mode="json")
        log_id_default = log_doc.pop("log_id")
        await target_db[Collections.AGENT_LOGS].update_one(
            {"post_id": post.post_id, "step_sequence": next_seq},
            {"$set": log_doc, "$setOnInsert": {"log_id": log_id_default}},
            upsert=True,
        )

    await target_db[Collections.POSTS].update_one(
        {
            "post_id": post.post_id,
            "pipeline_status": {
                "$in": [
                    PipelineStatus.INVESTIGATING.value,
                    PipelineStatus.COMPLETED.value,
                ]
            },
        },
        {"$set": {"pipeline_status": PipelineStatus.COMPLETED.value}},
    )

    log.info(
        "verdict %s -> %-18s conf=%.3f prio=%.3f fragile=%s abstained=%s",
        post.post_id[:8],
        persisted.label.value,
        persisted.confidence,
        persisted.priority_score,
        persisted.fragile,
        persisted.abstained,
    )
    return persisted

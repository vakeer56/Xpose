"""Verdict engine (Phase 5 Part A): fusion, calibration, disambiguation, and abstention.

Hard rules:
* Never imports or queries evaluation label tables or feed-generator modules.
* Loads Platt logistic calibration parameters at runtime from ``settings.calibration_path``
  (written offline on the dev split by the evaluation calibration script), falling back
  cleanly to sensible defaults when the calibration file is absent.
* Combines executed ``tool_results`` weighted by ``tool_weight * reliability`` using the
  latest versioned weights from ``tool_weights`` (recording the weight version map in a
  final ``tool_name="verdict"`` row in ``agent_logs`` and in ``Evidence.note``).
* Treats tools in ``skipped_tools`` strictly as "not run" and gives zero fusion weight to
  ``reliability == 0`` results.
* Confidence definition:
  - Non-authentic labels (``AI_GENERATED``, ``MANIPULATED``, ``MISLEADING_CONTEXT``):
    ``confidence = P(non-authentic)`` (calibrated posterior probability).
  - ``AUTHENTIC``: ``confidence = 1 - P(non-authentic) = P(authentic)``.
  - ``UNCERTAIN`` (``abstained = True``): ``0.0`` when zero directional evidence exists,
    otherwise ``min(0.57, max(P(non-authentic), 1 - P(non-authentic)))``.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.config import Settings, get_settings
from app.db import DEFAULT_INITIAL_TOOL_WEIGHTS, Collections
from app.models import (
    AgentLog,
    Evidence,
    HumanReviewState,
    PipelineStatus,
    Post,
    ToolResult,
    Verdict,
    VerdictLabel,
    new_id,
    utcnow,
)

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


async def load_active_tool_weights(db: AsyncDatabase | None = None) -> ActiveToolWeights:
    """Load the highest-version weight per tool from ``tool_weights`` (with v1 defaults)."""
    weights = dict(DEFAULT_INITIAL_TOOL_WEIGHTS)
    versions = {k: 1 for k in DEFAULT_INITIAL_TOOL_WEIGHTS}
    if db is None:
        return ActiveToolWeights(weights=weights, versions=versions)

    docs = await db[Collections.TOOL_WEIGHTS].find({}, {"_id": 0}).to_list(length=None)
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
    has_synthetic_marker: bool
    has_edit_marker: bool
    has_edited_copy: bool
    has_context_falsehood: bool
    camera_exif_present: bool
    marker_type: str | None
    evidence: list[Evidence]


def fuse_tool_results(
    post: Post,
    tool_results: Mapping[str, ToolResult],
    *,
    skipped_tools: Mapping[str, str] | None = None,
    cap_dropped_tools: Sequence[str] = (),
    tool_weights: ActiveToolWeights | None = None,
    calibration: CalibrationParams | None = None,
    settings: Settings | None = None,
) -> FusionAnalysis:
    """Reliability-weighted fusion over executed tools (skipped tools are not run)."""
    del skipped_tools  # skipped tools are intentionally excluded from fusion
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

    marker_type = str(meta_active.details["marker_type"]) if (meta_active and meta_active.details.get("marker_type")) else None
    camera_exif_present = bool(meta_active and meta_active.details.get("camera_exif_present"))
    has_synthetic_marker = marker_type == "synthetic_ai"
    has_edit_marker = marker_type in EDIT_MARKER_TYPES
    has_edited_copy = bool(prov_active and int(prov_active.details.get("edited_copy_count", 0)) >= 1)
    has_caption_conflict = bool(prov_active and prov_active.details.get("conflicting_caption_posts"))
    has_claim_contradiction = bool(
        claim_active
        and (claim_active.details.get("match_status") == "contradicts" or claim_active.score >= 0.75)
    )
    has_context_falsehood = has_claim_contradiction or has_caption_conflict
    has_localized_edit = has_edit_marker or has_edited_copy

    evidence: list[Evidence] = []
    raw_z = 0.0
    total_eff_w = 0.0
    directional_w = 0.0
    visual_fake_logit = 0.0
    visual_auth_logit = 0.0
    context_fake_logit = 0.0

    for tool_name, res in tool_results.items():
        w = tw.weights.get(tool_name, 1.0)
        ver = tw.versions.get(tool_name, 1)
        eff_w = round(max(0.0, w * res.reliability), 4)
        total_eff_w += eff_w

        note_parts = [f"score={res.score:.2f}", f"rel={res.reliability:.2f}", f"w={w:.2f}(v{ver})"]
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
        # 1. Authentic visual provenance does not refute a proven false caption (MISLEADING_CONTEXT).
        if has_context_falsehood and tool_name in ("metadata", "classifier", "provenance") and contrib < 0:
            continue
        # 2. Natural whole-image camera grain on an explicit localized edit (e.g. Apple Photos
        #    Clean Up or Photoshop or dHash edited_copy) confirms an edited real capture
        #    (MANIPULATED) rather than refuting the edit marker.
        if has_localized_edit and tool_name == "classifier" and contrib < 0:
            continue

        raw_z += contrib
        directional_w += eff_w

    # Unresolved visual-vs-visual contradiction (e.g. clean camera EXIF with no edit marker vs
    # high synthetic classifier probability -> possible EXIF spoofing vs classifier false alarm)
    unresolved_visual_conflict = bool(
        not has_localized_edit
        and not has_context_falsehood
        and visual_fake_logit >= 0.70
        and visual_auth_logit >= 0.70
    )

    penalized_z = raw_z
    if cap_dropped_tools:
        penalized_z *= s.verdict_cap_drop_penalty ** len(cap_dropped_tools)

    unchecked_substantive_caption = bool(
        "claim_check" in cap_dropped_tools
        and _substantive_word_count(post.caption) >= 4
    )
    if unchecked_substantive_caption and penalized_z < 0:
        # Shrink authentic certainty when a substantive caption was skipped due to step cap
        penalized_z *= 0.35

    cal_z = cal.slope * penalized_z + cal.intercept
    # When zero directional evidence exists, anchor strictly at neutral 0.50 regardless of intercept
    p_non_auth = 0.50 if directional_w <= 0.0 else _clamp01(_sigmoid(cal_z))

    # Add transparent zero-weight evidence note for any informative tool dropped by step cap
    for dropped in cap_dropped_tools:
        evidence.append(
            Evidence(
                tool=dropped,
                finding=f"Tool '{dropped}' was skipped because the orchestrator step cap bound.",
                weight=0.0,
                note="dropped_by_cap=true (not run; confidence discounted)",
            )
        )

    del clf_active  # used via tool_results loop and downstream disambiguation
    return FusionAnalysis(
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
        has_synthetic_marker=has_synthetic_marker,
        has_edit_marker=has_edit_marker,
        has_edited_copy=has_edited_copy,
        has_context_falsehood=has_context_falsehood,
        camera_exif_present=camera_exif_present,
        marker_type=marker_type,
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
        )
        if analysis.directional_weight <= 0.0 or analysis.unresolved_visual_conflict:
            return ConfidenceEstimate(
                confidence=0.0,
                direction="undecided",
                p_non_authentic=analysis.p_non_authentic,
                fake_mass=_clamp01(_sigmoid(analysis.visual_fake_logit + analysis.context_fake_logit) - 0.5) * 2.0,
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


# ---------------------------------------------------------------- disambiguation & formatting
def _disambiguate_non_authentic_label(
    analysis: FusionAnalysis,
    tool_results: Mapping[str, ToolResult],
) -> VerdictLabel:
    clf = tool_results.get("classifier")
    high_synth_clf = bool(clf is not None and clf.reliability > 0.0 and clf.score >= 0.68)

    # 1. Genuine/unmodified media paired with a contradicted claim or conflicting reuse caption
    has_visual_tamper_or_ai = (
        analysis.has_synthetic_marker
        or analysis.has_edit_marker
        or analysis.has_edited_copy
        or high_synth_clf
    )
    if analysis.has_context_falsehood and not has_visual_tamper_or_ai:
        return VerdictLabel.MISLEADING_CONTEXT

    # 2. Edited real capture / composite AI edit / perceptual dHash edit -> MANIPULATED
    if analysis.camera_exif_present and analysis.has_edit_marker:
        return VerdictLabel.MANIPULATED
    if analysis.camera_exif_present and analysis.has_synthetic_marker and not high_synth_clf:
        return VerdictLabel.MANIPULATED
    if analysis.has_edit_marker and not analysis.has_synthetic_marker:
        return VerdictLabel.MANIPULATED
    if analysis.has_edited_copy and not analysis.has_synthetic_marker:
        return VerdictLabel.MANIPULATED

    # 3. Fully synthetic AI generation
    if analysis.has_synthetic_marker or high_synth_clf:
        return VerdictLabel.AI_GENERATED

    # 4. Fallback when coordinated duplicate amplification or context signal drove P(non-authentic)
    if analysis.has_context_falsehood:
        return VerdictLabel.MISLEADING_CONTEXT
    prov = tool_results.get("provenance")
    if prov is not None and prov.details.get("campaign_signal"):
        return VerdictLabel.MISLEADING_CONTEXT
    return VerdictLabel.MANIPULATED


def _compute_priority_score(
    post: Post,
    label: VerdictLabel,
    p_non_auth: float,
    abstained: bool,
) -> float:
    reach = _clamp01(math.log1p(post.engagement_count) / math.log1p(1_000))
    triage = post.triage_score if post.triage_score is not None else 0.40
    exposure = 0.55 * triage + 0.45 * reach

    if label is VerdictLabel.AUTHENTIC:
        return round(_clamp01(0.15 * p_non_auth + 0.05 * exposure), 4)
    if abstained or label is VerdictLabel.UNCERTAIN:
        return round(_clamp01(0.45 * p_non_auth + 0.40 * exposure), 4)
    return round(_clamp01(0.65 * p_non_auth + 0.35 * exposure), 4)


def _build_summary_and_counterfactual(
    label: VerdictLabel,
    confidence: float,
    analysis: FusionAnalysis,
    cap_dropped_tools: Sequence[str],
) -> tuple[str, str]:
    ranked = sorted(
        [e for e in analysis.evidence if e.weight > 0.0],
        key=lambda e: e.weight,
        reverse=True,
    )
    lead_finding = ranked[0].finding if ranked else "No reliable forensic signals could be extracted."
    second_finding = f" {ranked[1].finding}" if len(ranked) >= 2 and ranked[1].weight >= 0.25 else ""
    cap_note = (
        f" Note: {', '.join(cap_dropped_tools)} was skipped due to the step cap."
        if cap_dropped_tools
        else ""
    )

    if label is VerdictLabel.AI_GENERATED:
        summary = (
            f"Likely AI-generated media (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{cap_note}"
        )
        counterfactual = (
            "Verifiable original camera capture provenance (hardware EXIF/C2PA capture signature) "
            "and natural sensor-noise pixel statistics would shift this away from AI_GENERATED."
        )
    elif label is VerdictLabel.MANIPULATED:
        summary = (
            f"Likely edited or manipulated media (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{cap_note}"
        )
        counterfactual = (
            "An unaltered original capture file with intact camera provenance and no composite-edit, "
            "editor-software, or perceptual-hash modification markers would change this verdict to AUTHENTIC."
        )
    elif label is VerdictLabel.MISLEADING_CONTEXT:
        summary = (
            f"Misleading context on authentic or reused content (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}{cap_note}"
        )
        counterfactual = (
            "Independent corroboration from a trusted record matching the caption's claimed event, "
            "location, and date would overturn this MISLEADING_CONTEXT verdict."
        )
    elif label is VerdictLabel.AUTHENTIC:
        summary = (
            f"Consistent with authentic content (calibrated confidence {confidence:.0%}). "
            f"{lead_finding}{second_finding}"
        )
        counterfactual = (
            "Discovery of synthetic generation artifacts, perceptual-hash tampering against an "
            "earlier source, or a factual contradiction in the caption would raise risk above the review threshold."
        )
    else:
        if analysis.unresolved_visual_conflict:
            reason_clause = "Forensic tools produced conflicting visual signals that require human review."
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
) -> tuple[Verdict, FusionAnalysis]:
    """Pure verdict computation from executed tool results + weights + calibration."""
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
    )

    abstain_low = cal.abstain_low if cal.abstain_low is not None else s.verdict_abstain_low
    abstain_high = cal.abstain_high if cal.abstain_high is not None else s.verdict_abstain_high
    p = analysis.p_non_authentic

    insufficient_evidence = analysis.directional_weight < s.verdict_min_effective_weight
    in_abstain_band = abstain_low < p < abstain_high
    blocked_authentic = p <= abstain_low and analysis.unchecked_substantive_caption

    if (
        insufficient_evidence
        or in_abstain_band
        or analysis.unresolved_visual_conflict
        or blocked_authentic
    ):
        label = VerdictLabel.UNCERTAIN
        abstained = True
        confidence = (
            0.0
            if analysis.directional_weight <= 0.0
            else round(min(0.57, max(p, 1.0 - p)), 4)
        )
    elif p >= abstain_high:
        label = _disambiguate_non_authentic_label(analysis, tool_results)
        abstained = False
        # Explicit rule: for non-authentic labels, confidence is calibrated P(non-authentic)
        confidence = round(p, 4)
    else:
        label = VerdictLabel.AUTHENTIC
        abstained = False
        confidence = round(1.0 - p, 4)

    priority = _compute_priority_score(post, label, p, abstained)
    summary, counterfactual = _build_summary_and_counterfactual(
        label, confidence, analysis, cap_dropped_tools
    )

    verdict = Verdict(
        post_id=post.post_id,
        label=label,
        confidence=confidence,
        priority_score=priority,
        summary=summary,
        evidence=analysis.evidence,
        abstained=abstained,
        counterfactual=counterfactual,
    )
    return verdict, analysis


# ---------------------------------------------------------------- idempotent persistence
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
) -> Verdict:
    """Compute verdict, idempotently upsert ``verdicts`` + audit log, and mark ``COMPLETED``.

    Order of operations is crash-safe so callers (``orchestrator``) can mark the step-1
    claim ``completed`` strictly LAST:
    1. Load latest versioned ``tool_weights`` & calibration parameters.
    2. Upsert ``verdicts`` on unique ``post_id`` (preserving ``verdict_id`` and
       ``human_review_state`` on retry via ``$setOnInsert``).
    3. Upsert the ``tool_name="verdict"`` row in ``agent_logs`` recording the exact
       ``tool_weight_versions`` and ``calibration_version`` used.
    4. Idempotently transition ``posts.pipeline_status`` from ``INVESTIGATING`` to ``COMPLETED``.
    """
    s = settings or get_settings()
    target_db = db if db is not None else appdb.get_db(s)
    tw = await load_active_tool_weights(target_db)
    cal = calibration or load_calibration(s.calibration_path)

    verdict, analysis = decide_verdict(
        post,
        tool_results,
        skipped_tools=skipped_tools,
        cap_dropped_tools=cap_dropped_tools,
        tool_weights=tw,
        calibration=cal,
        settings=s,
    )

    raw_doc = verdict.model_dump(mode="json")
    verdict_id_default = raw_doc.pop("verdict_id")
    review_state_default = raw_doc.pop("human_review_state")

    await target_db[Collections.VERDICTS].update_one(
        {"post_id": post.post_id},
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
        {"post_id": post.post_id}, {"_id": 0}
    )
    persisted = Verdict.model_validate(stored_doc) if stored_doc else verdict

    if verdict_step_sequence is not None:
        used_tools = sorted({*tool_results.keys(), *(skipped_tools or {}).keys()})
        verdict_log = AgentLog(
            post_id=post.post_id,
            step_sequence=verdict_step_sequence,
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
            {"post_id": post.post_id, "step_sequence": verdict_step_sequence},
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
        "verdict %s -> %-18s conf=%.3f p_fake=%.3f abstained=%s",
        post.post_id[:8],
        persisted.label.value,
        persisted.confidence,
        analysis.p_non_authentic,
        persisted.abstained,
    )
    return persisted

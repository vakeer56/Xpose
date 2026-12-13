"""Reviewer-in-the-loop confirm/override actions and synchronized tool_weights versioning.

Crash-safety & idempotency contract:
1. Ensure ``reviews`` row is atomically inserted first (unique ``verdict_id`` index),
   capturing ``original_label`` and ``original_confidence`` before mutating ``verdicts``.
2. Idempotently update ``verdicts`` (``human_review_state``, ``label``, ``abstained``,
   and recomputed ``priority_score``).
3. For directional overrides, idempotently append a synchronized new ``version`` across
   all four tools in ``tool_weights`` (never editing old rows, and skipping if no
   weight actually changes or if ``new_label == UNCERTAIN``). Tagging ``reason`` with
   ``review:<review_id>:...`` guarantees a retry after a mid-flight crash finishes the
   missing step without duplicating ``reviews`` or double-bumping ``tool_weights``.
4. Idempotently record a ``human_review`` audit row in ``agent_logs``.

Never reads or references evaluation labels; reviewer decisions are the sole feedback signal.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app import db as appdb
from app import verdict as verdict_engine
from app.config import Settings, get_settings
from app.db import Collections, DEFAULT_INITIAL_TOOL_WEIGHTS
from app.models import (
    AgentLog,
    HumanReviewState,
    Post,
    Review,
    ReviewAction,
    ToolResult,
    ToolWeight,
    Verdict,
    VerdictLabel,
)

log = logging.getLogger("xpose.reviews")

FORENSIC_TOOLS: tuple[str, ...] = tuple(DEFAULT_INITIAL_TOOL_WEIGHTS.keys())

_NON_AUTHENTIC_LABELS: frozenset[VerdictLabel] = frozenset(
    {
        VerdictLabel.AI_GENERATED,
        VerdictLabel.MANIPULATED,
        VerdictLabel.MISLEADING_CONTEXT,
    }
)


class ReviewError(Exception):
    """Domain error mapped cleanly to HTTP status codes in ``api.py``."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class WeightChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    before: float
    after: float
    delta: float
    outcome: str


class ToolWeightSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    weights: dict[str, float]
    reason: str = ""
    created_at: datetime | None = None


class ReviewOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review: Review
    verdict: Verdict
    idempotent_replay: bool = False
    version_before: int = Field(ge=1)
    version_after: int = Field(ge=1)
    weights_updated: bool = False
    weight_changes: list[WeightChange] = Field(default_factory=list)


def _clamp_weight(value: float, settings: Settings) -> float:
    lo = settings.review_weight_min
    hi = settings.review_weight_max
    return round(max(lo, min(hi, value)), 4)


def compute_weight_updates(
    current_weights: dict[str, float],
    *,
    target_label: VerdictLabel,
    executed_tool_outputs: dict[str, dict[str, Any]],
    settings: Settings,
) -> tuple[dict[str, float], list[WeightChange], bool]:
    """Compute bounded per-tool weight updates from an override's target label.

    Returns ``(new_weights, changes, any_changed)``.
    """
    if target_label is VerdictLabel.UNCERTAIN:
        changes = [
            WeightChange(
                tool=tool,
                before=round(current_weights.get(tool, 1.0), 4),
                after=round(current_weights.get(tool, 1.0), 4),
                delta=0.0,
                outcome="unchanged_uncertain_override",
            )
            for tool in FORENSIC_TOOLS
        ]
        return ({t: round(current_weights.get(t, 1.0), 4) for t in FORENSIC_TOOLS}, changes, False)

    target_is_non_auth = target_label in _NON_AUTHENTIC_LABELS
    new_weights: dict[str, float] = {}
    changes: list[WeightChange] = []
    any_changed = False

    for tool in FORENSIC_TOOLS:
        old_w = round(float(current_weights.get(tool, 1.0)), 4)
        out = executed_tool_outputs.get(tool)
        if not out or out.get("skipped") is True:
            new_weights[tool] = old_w
            changes.append(
                WeightChange(tool=tool, before=old_w, after=old_w, delta=0.0, outcome="not_run")
            )
            continue

        reliability = float(out.get("reliability", 0.0) or 0.0)
        score = float(out.get("score", 0.5) or 0.5)
        if reliability <= 0.0:
            new_weights[tool] = old_w
            changes.append(
                WeightChange(
                    tool=tool, before=old_w, after=old_w, delta=0.0, outcome="zero_reliability"
                )
            )
            continue

        deviation = abs(score - 0.5)
        if deviation <= settings.review_neutral_band:
            new_weights[tool] = old_w
            changes.append(
                WeightChange(tool=tool, before=old_w, after=old_w, delta=0.0, outcome="neutral")
            )
            continue

        tool_lean_non_auth = score > 0.5
        was_right = tool_lean_non_auth == target_is_non_auth
        strength = min(1.0, 2.0 * deviation)
        raw_delta = settings.review_weight_step * reliability * strength
        signed_delta = raw_delta if was_right else -raw_delta
        new_w = _clamp_weight(old_w + signed_delta, settings)
        actual_delta = round(new_w - old_w, 4)
        if abs(actual_delta) >= 1e-6:
            any_changed = True
        new_weights[tool] = new_w
        changes.append(
            WeightChange(
                tool=tool,
                before=old_w,
                after=new_w,
                delta=actual_delta,
                outcome="right" if was_right else "wrong",
            )
        )

    return new_weights, changes, any_changed


async def _load_executed_tool_outputs(
    target_db: AsyncDatabase,
    post_id: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, ToolResult]]:
    raw_logs = (
        await target_db[Collections.AGENT_LOGS]
        .find(
            {"post_id": post_id, "tool_name": {"$in": list(FORENSIC_TOOLS)}},
            {"_id": 0},
        )
        .sort([("step_sequence", ASCENDING)])
        .to_list(length=50)
    )
    outputs: dict[str, dict[str, Any]] = {}
    tool_results: dict[str, ToolResult] = {}
    for row in raw_logs:
        tool_name = str(row.get("tool_name") or "")
        out = dict(row.get("tool_output") or {})
        outputs[tool_name] = out
        if out.get("skipped") is not True and "score" in out and "reliability" in out:
            tool_results[tool_name] = ToolResult(
                score=float(out["score"]),
                finding=str(out.get("finding") or ""),
                reliability=float(out["reliability"]),
                details=dict(out.get("details") or {}),
            )
    return outputs, tool_results


async def _get_version_snapshot(
    target_db: AsyncDatabase,
    version: int,
) -> ToolWeightSnapshot | None:
    docs = (
        await target_db[Collections.TOOL_WEIGHTS]
        .find({"version": version}, {"_id": 0})
        .to_list(length=20)
    )
    if not docs:
        return None
    weights = {t: float(DEFAULT_INITIAL_TOOL_WEIGHTS[t]) for t in FORENSIC_TOOLS}
    reason = ""
    created_at: datetime | None = None
    for d in docs:
        t = str(d.get("tool") or "")
        if t in weights:
            weights[t] = round(float(d.get("weight", 1.0)), 4)
        if not reason and d.get("reason"):
            reason = str(d["reason"])
        if created_at is None and d.get("created_at"):
            created_at = d["created_at"]
    return ToolWeightSnapshot(
        version=version,
        weights=weights,
        reason=reason,
        created_at=created_at,
    )


async def list_tool_weight_history(
    target_db: AsyncDatabase,
    *,
    limit: int = 20,
) -> tuple[int, dict[str, float], list[ToolWeightSnapshot]]:
    """Return ``(active_version, active_weights, chronological_snapshots_desc)``."""
    docs = (
        await target_db[Collections.TOOL_WEIGHTS]
        .find({}, {"_id": 0})
        .sort([("version", DESCENDING), ("tool", ASCENDING)])
        .to_list(length=max(limit * len(FORENSIC_TOOLS), 40))
    )
    if not docs:
        defaults = {t: float(DEFAULT_INITIAL_TOOL_WEIGHTS[t]) for t in FORENSIC_TOOLS}
        return 1, defaults, [ToolWeightSnapshot(version=1, weights=defaults, reason="initial_default_v1")]

    by_ver: dict[int, list[dict[str, Any]]] = {}
    for d in docs:
        v = int(d.get("version", 1))
        by_ver.setdefault(v, []).append(d)

    snapshots: list[ToolWeightSnapshot] = []
    for ver in sorted(by_ver.keys(), reverse=True)[:limit]:
        weights = {t: float(DEFAULT_INITIAL_TOOL_WEIGHTS[t]) for t in FORENSIC_TOOLS}
        reason = ""
        created_at: datetime | None = None
        for d in by_ver[ver]:
            t = str(d.get("tool") or "")
            if t in weights:
                weights[t] = round(float(d.get("weight", 1.0)), 4)
            if not reason and d.get("reason"):
                reason = str(d["reason"])
            if created_at is None and d.get("created_at"):
                created_at = d["created_at"]
        snapshots.append(
            ToolWeightSnapshot(
                version=ver,
                weights=weights,
                reason=reason,
                created_at=created_at,
            )
        )

    latest = snapshots[0]
    return latest.version, dict(latest.weights), snapshots


async def _ensure_synchronized_weights_version(
    target_db: AsyncDatabase,
    *,
    review_id: str,
    new_weights: dict[str, float],
    reason: str,
) -> tuple[int, int, dict[str, float], dict[str, float]]:
    """Idempotently write one synchronized version across all four tools.

    If rows tagged with ``review:<review_id>:`` already exist (crash-retry replay),
    returns the existing before/after versions without inserting a duplicate version.
    """
    reason_prefix = f"review:{review_id}:"
    existing_for_review = (
        await target_db[Collections.TOOL_WEIGHTS]
        .find({"reason": {"$regex": f"^{reason_prefix}"}}, {"_id": 0})
        .to_list(length=len(FORENSIC_TOOLS))
    )
    if existing_for_review:
        ver_after = max(int(d.get("version", 1)) for d in existing_for_review)
        ver_before = max(1, ver_after - 1)
        snap_before = await _get_version_snapshot(target_db, ver_before)
        snap_after = await _get_version_snapshot(target_db, ver_after)
        before_w = snap_before.weights if snap_before else dict(DEFAULT_INITIAL_TOOL_WEIGHTS)
        after_w = snap_after.weights if snap_after else dict(new_weights)
        return ver_before, ver_after, before_w, after_w

    for _attempt in range(5):
        latest_doc = await target_db[Collections.TOOL_WEIGHTS].find_one(
            {},
            {"_id": 0, "version": 1},
            sort=[("version", DESCENDING)],
        )
        ver_before = int(latest_doc["version"]) if latest_doc else 1
        snap_before = await _get_version_snapshot(target_db, ver_before)
        before_w = snap_before.weights if snap_before else dict(DEFAULT_INITIAL_TOOL_WEIGHTS)
        ver_after = ver_before + 1

        rows = [
            ToolWeight(
                tool=tool,
                weight=round(float(new_weights.get(tool, before_w.get(tool, 1.0))), 4),
                version=ver_after,
                reason=reason,
            ).model_dump(mode="json")
            for tool in FORENSIC_TOOLS
        ]
        try:
            await target_db[Collections.TOOL_WEIGHTS].insert_many(rows, ordered=True)
            return ver_before, ver_after, before_w, {r["tool"]: r["weight"] for r in rows}
        except DuplicateKeyError:
            # Either another worker completed this exact review or bumped the version concurrently
            recheck = (
                await target_db[Collections.TOOL_WEIGHTS]
                .find({"reason": {"$regex": f"^{reason_prefix}"}}, {"_id": 0})
                .to_list(length=len(FORENSIC_TOOLS))
            )
            if recheck:
                ver_after = max(int(d.get("version", 1)) for d in recheck)
                ver_before = max(1, ver_after - 1)
                snap_b = await _get_version_snapshot(target_db, ver_before)
                snap_a = await _get_version_snapshot(target_db, ver_after)
                return (
                    ver_before,
                    ver_after,
                    snap_b.weights if snap_b else dict(DEFAULT_INITIAL_TOOL_WEIGHTS),
                    snap_a.weights if snap_a else dict(new_weights),
                )
            continue

    raise ReviewError(status_code=409, detail="Concurrent tool_weights version conflict; retry review.")


async def _ensure_review_audit_log(
    target_db: AsyncDatabase,
    *,
    post_id: str,
    review: Review,
    verdict: Verdict,
    version_before: int,
    version_after: int,
    weights_updated: bool,
) -> None:
    existing = await target_db[Collections.AGENT_LOGS].find_one(
        {"post_id": post_id, "tool_name": "human_review"},
        {"_id": 0},
    )
    if existing is not None:
        return

    for _ in range(3):
        last_log = await target_db[Collections.AGENT_LOGS].find_one(
            {"post_id": post_id},
            {"_id": 0, "step_sequence": 1},
            sort=[("step_sequence", DESCENDING)],
        )
        next_seq = (int(last_log["step_sequence"]) + 1) if last_log else 1
        row = AgentLog(
            post_id=post_id,
            step_sequence=next_seq,
            tool_name="human_review",
            tool_input={
                "review_id": review.review_id,
                "verdict_id": review.verdict_id,
                "action": review.action.value,
                "new_label": review.new_label.value if review.new_label else None,
            },
            tool_output={
                "human_review_state": verdict.human_review_state.value,
                "original_label": review.original_label.value if review.original_label else None,
                "final_label": verdict.label.value,
                "priority_score": verdict.priority_score,
                "weights_updated": weights_updated,
                "weight_version_before": version_before,
                "weight_version_after": version_after,
            },
            agent_reasoning=(
                f"Reviewer {review.action.value} -> {verdict.label.value}"
                + (f" ({review.note})" if review.note else "")
            ),
        )
        try:
            await target_db[Collections.AGENT_LOGS].insert_one(row.model_dump(mode="json"))
            return
        except DuplicateKeyError:
            existing_now = await target_db[Collections.AGENT_LOGS].find_one(
                {"post_id": post_id, "tool_name": "human_review"},
                {"_id": 0},
            )
            if existing_now is not None:
                return


async def submit_review(
    verdict_id: str,
    *,
    action: ReviewAction,
    new_label: VerdictLabel | None = None,
    note: str = "",
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    before_weights_hook: Callable[[], Awaitable[None]] | None = None,
) -> ReviewOutcome:
    """Apply a human confirm/override action idempotently and crash-safely."""
    s = settings or get_settings()
    target_db = db if db is not None else appdb.get_db(s)

    verdict_doc = await target_db[Collections.VERDICTS].find_one(
        {"verdict_id": verdict_id}, {"_id": 0}
    )
    if verdict_doc is None:
        raise ReviewError(status_code=404, detail="Verdict not found")
    verdict = Verdict.model_validate(verdict_doc)

    # Validate action + label semantics
    if action is ReviewAction.CONFIRM:
        if new_label is not None and new_label is not verdict.label:
            raise ReviewError(
                status_code=422,
                detail="Confirm action cannot specify a different new_label; use override instead.",
            )
        target_new_label: VerdictLabel | None = None
    else:
        if new_label is None:
            raise ReviewError(
                status_code=422,
                detail="Override action requires a valid new_label.",
            )
        if verdict.human_review_state is HumanReviewState.PENDING and new_label is verdict.label:
            raise ReviewError(
                status_code=422,
                detail="Override new_label must differ from the current verdict label.",
            )
        target_new_label = new_label

    # Step 1: Atomically claim/insert the Review row first (capturing original_label & confidence)
    cleaned_note = note.strip()[:500]
    candidate_review = Review(
        verdict_id=verdict.verdict_id,
        action=action,
        new_label=target_new_label,
        original_label=verdict.label,
        original_confidence=verdict.confidence,
        note=cleaned_note,
    )
    await target_db[Collections.REVIEWS].update_one(
        {"verdict_id": verdict.verdict_id},
        {"$setOnInsert": candidate_review.model_dump(mode="json")},
        upsert=True,
    )
    stored_review_doc = await target_db[Collections.REVIEWS].find_one(
        {"verdict_id": verdict.verdict_id}, {"_id": 0}
    )
    if stored_review_doc is None:
        raise ReviewError(status_code=500, detail="Failed to persist review record.")
    stored_review = Review.model_validate(stored_review_doc)

    # Conflict check if a different review was already recorded for this verdict
    if stored_review.action is not action or (
        action is ReviewAction.OVERRIDE and stored_review.new_label is not target_new_label
    ):
        raise ReviewError(
            status_code=409,
            detail=(
                f"Verdict already reviewed as {stored_review.action.value}"
                + (
                    f" ({stored_review.new_label.value})"
                    if stored_review.new_label
                    else ""
                )
            ),
        )

    was_already_fully_applied = verdict.human_review_state is not HumanReviewState.PENDING

    # Load post + executed tool outputs for priority recomputation and weight updates
    post_doc = await target_db[Collections.POSTS].find_one({"post_id": verdict.post_id}, {"_id": 0})
    post = Post.model_validate(post_doc) if post_doc else None
    executed_outputs, tool_results = await _load_executed_tool_outputs(target_db, verdict.post_id)

    # Step 2: Idempotently update Verdict state, label, and priority_score
    target_state = (
        HumanReviewState.CONFIRMED
        if stored_review.action is ReviewAction.CONFIRM
        else HumanReviewState.OVERRIDDEN
    )
    final_label = (
        stored_review.new_label
        if stored_review.action is ReviewAction.OVERRIDE and stored_review.new_label is not None
        else verdict.label
    )
    final_abstained = final_label is VerdictLabel.UNCERTAIN

    if post is not None:
        recomputed_priority = verdict_engine.compute_priority_score(
            post,
            label=final_label,
            confidence=verdict.confidence,
            abstained=final_abstained,
            tool_results=tool_results,
            settings=s,
        )
    else:
        recomputed_priority = verdict.priority_score

    if stored_review.action is ReviewAction.CONFIRM:
        new_priority = verdict.priority_score
    elif final_label is VerdictLabel.AUTHENTIC:
        # Overridden to AUTHENTIC drops down the reviewer queue
        new_priority = recomputed_priority
    else:
        # Overridden to fake/non-authentic keeps at least its original high rank
        new_priority = max(verdict.priority_score, recomputed_priority)

    if (
        verdict.human_review_state is not target_state
        or verdict.label is not final_label
        or abs(verdict.priority_score - new_priority) >= 1e-6
    ):
        await target_db[Collections.VERDICTS].update_one(
            {"verdict_id": verdict.verdict_id},
            {
                "$set": {
                    "human_review_state": target_state.value,
                    "label": final_label.value,
                    "abstained": final_abstained,
                    "priority_score": round(float(new_priority), 4),
                }
            },
        )
        updated_doc = await target_db[Collections.VERDICTS].find_one(
            {"verdict_id": verdict.verdict_id}, {"_id": 0}
        )
        if updated_doc is not None:
            verdict = Verdict.model_validate(updated_doc)

    # Optional test hook to simulate a process crash between Verdict update and tool_weights write
    if before_weights_hook is not None:
        await before_weights_hook()

    # Step 3: Synchronized tool_weights version bump (OVERRIDE only, when weights change)
    active_tw = await verdict_engine.load_active_tool_weights(target_db)
    cur_ver = max(active_tw.versions.values()) if active_tw.versions else 1
    version_before = cur_ver
    version_after = cur_ver
    weights_updated = False
    completed_missing_weights = False
    weight_changes: list[WeightChange] = []

    if stored_review.action is ReviewAction.OVERRIDE and final_label is not VerdictLabel.UNCERTAIN:
        reason_prefix = f"review:{stored_review.review_id}:"
        already_written = await target_db[Collections.TOOL_WEIGHTS].find_one(
            {"reason": {"$regex": f"^{reason_prefix}"}},
            {"_id": 0},
        )
        if already_written is not None:
            # Crash-recovery replay: finish reconstructing before/after without re-bumping
            ver_after = int(already_written.get("version", cur_ver))
            ver_before = max(1, ver_after - 1)
            snap_b = await _get_version_snapshot(target_db, ver_before)
            snap_a = await _get_version_snapshot(target_db, ver_after)
            b_w = snap_b.weights if snap_b else dict(DEFAULT_INITIAL_TOOL_WEIGHTS)
            a_w = snap_a.weights if snap_a else dict(active_tw.weights)
            version_before = ver_before
            version_after = ver_after
            weights_updated = True
            weight_changes = [
                WeightChange(
                    tool=t,
                    before=round(b_w.get(t, 1.0), 4),
                    after=round(a_w.get(t, 1.0), 4),
                    delta=round(a_w.get(t, 1.0) - b_w.get(t, 1.0), 4),
                    outcome="applied",
                )
                for t in FORENSIC_TOOLS
            ]
        else:
            new_weights, weight_changes, any_changed = compute_weight_updates(
                active_tw.weights,
                target_label=final_label,
                executed_tool_outputs=executed_outputs,
                settings=s,
            )
            if any_changed:
                orig = stored_review.original_label or verdict.label
                reason = (
                    f"review:{stored_review.review_id}:override:"
                    f"{orig.value}->{final_label.value}"
                )
                version_before, version_after, _, _ = await _ensure_synchronized_weights_version(
                    target_db,
                    review_id=stored_review.review_id,
                    new_weights=new_weights,
                    reason=reason,
                )
                weights_updated = True
                completed_missing_weights = True
                log.info(
                    "tool_weights bumped v%d -> v%d via review %s (%s -> %s)",
                    version_before,
                    version_after,
                    stored_review.review_id[:8],
                    orig.value,
                    final_label.value,
                )
    else:
        weight_changes = [
            WeightChange(
                tool=t,
                before=round(active_tw.weights.get(t, 1.0), 4),
                after=round(active_tw.weights.get(t, 1.0), 4),
                delta=0.0,
                outcome="confirmed" if stored_review.action is ReviewAction.CONFIRM else "uncertain",
            )
            for t in FORENSIC_TOOLS
        ]

    # Step 4: Idempotent human_review audit log
    await _ensure_review_audit_log(
        target_db,
        post_id=verdict.post_id,
        review=stored_review,
        verdict=verdict,
        version_before=version_before,
        version_after=version_after,
        weights_updated=weights_updated,
    )

    return ReviewOutcome(
        review=stored_review,
        verdict=verdict,
        idempotent_replay=was_already_fully_applied and not completed_missing_weights,
        version_before=version_before,
        version_after=version_after,
        weights_updated=weights_updated,
        weight_changes=weight_changes,
    )

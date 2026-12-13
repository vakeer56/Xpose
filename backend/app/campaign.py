"""Coordinated campaign detection & retroactive PENDING verdict promotion (Phase 5 Part B).

Hard rules:
* Never imports or queries evaluation label tables or feed-generator modules, and never
  writes campaign fields onto ``posts`` documents.
* Stores one ``CampaignAlert`` per coordinated cluster in ``Collections.CAMPAIGNS``, keyed
  by ``anchor_post_id`` (unique index on the earliest ``(ingested_at, post_id)`` member in
  the connected cluster, never a fixed time bucket) so late arrivals update the same alert.
* Distinguishes organic virality from coordinated amplification: requires at least
  ``campaign_min_accounts`` distinct authors in the lookback window PLUS either
  ``>= campaign_min_young_accounts`` young accounts or synchronized burst cadence
  ``median_gap_s <= campaign_burst_max_median_gap_s``.
* Campaign safety rules:
  - Never turns an ``AUTHENTIC`` verdict into a non-authentic one; if all members are
    ``AUTHENTIC``, lowers ``CampaignAlert.severity`` to ``"low"``.
  - Retroactively updates earlier cluster members ONLY when ``human_review_state == PENDING``,
    upgrading ``UNCERTAIN`` only when that member's own intrinsic tool evidence already
    leans non-authentic.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal

from pymongo import ASCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app import verdict as verdict_engine
from app.config import Settings, get_settings
from app.db import Collections
from app.models import (
    AgentLog,
    CampaignAlert,
    Evidence,
    HumanReviewState,
    PlatformType,
    Post,
    ToolResult,
    Verdict,
    VerdictLabel,
    new_id,
    utcnow,
)
from app.tools.classifier import ClassifierBackend
from app.verdict import ActiveToolWeights, CalibrationParams

log = logging.getLogger("xpose.campaign")

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "our", "out", "all", "just",
    "photo", "image", "video", "post", "look", "see", "check", "forwarding",
    "shared", "repost", "via",
})


def _substantive_tokens(caption: str) -> set[str]:
    return {
        w
        for w in _WORD_RE.findall((caption or "").lower())
        if len(w) >= 3 and w not in _STOPWORDS
    }


def _window_clause(anchor: datetime, window_minutes: float) -> dict[str, Any]:
    lo_dt = anchor - timedelta(minutes=max(window_minutes, 1.0))
    hi_dt = anchor + timedelta(minutes=5)
    lo_iso = (lo_dt - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")
    hi_iso = (hi_dt + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$or": [
            {"ingested_at": {"$gte": lo_iso, "$lte": hi_iso}},
            {"ingested_at": {"$gte": lo_dt, "$lte": hi_dt}},
        ]
    }


def _reconstruct_tools_from_logs(
    raw_logs: Sequence[dict[str, Any]],
) -> tuple[dict[str, ToolResult], dict[str, str], list[str]]:
    tool_results: dict[str, ToolResult] = {}
    skipped: dict[str, str] = {}
    cap_dropped: list[str] = []
    ordered = sorted(raw_logs, key=lambda d: int(d.get("step_sequence", 0)))
    for d in ordered:
        seq = int(d.get("step_sequence", 0))
        t_name = str(d.get("tool_name") or "")
        if seq < 1 or t_name in ("triage", "verdict", "self_check", "__claim__"):
            continue
        out = d.get("tool_output") or {}
        if out.get("skipped") is True:
            reason = str(out.get("reason") or "skipped")
            skipped[t_name] = reason
            if out.get("dropped_by_cap") is True:
                cap_dropped.append(t_name)
            continue
        if "score" in out and "reliability" in out:
            tool_results[t_name] = ToolResult.model_validate(out)
    return tool_results, skipped, cap_dropped


async def _discover_connected_post_ids(
    post: Post,
    db: AsyncDatabase,
    settings: Settings,
) -> tuple[set[str], dict[str, Any] | None]:
    """Bounded indexed lookup of media-hash peers, caption peers, and any existing alert."""
    connected: set[str] = {post.post_id}

    # 1. Two-hop BFS over provenance_edges (DUPLICATE / EDITED_COPY)
    frontier: set[str] = {post.post_id}
    for _ in range(2):
        if not frontier:
            break
        flist = list(frontier)
        edge_docs = await (
            db[Collections.PROVENANCE_EDGES]
            .find(
                {
                    "$or": [
                        {"source_post": {"$in": flist}},
                        {"target_post": {"$in": flist}},
                    ]
                },
                {"_id": 0},
            )
            .limit(200)
            .to_list(length=200)
        )
        next_frontier: set[str] = set()
        for ed in edge_docs:
            for key in ("source_post", "target_post"):
                pid = str(ed.get(key) or "")
                if pid and pid not in connected:
                    connected.add(pid)
                    next_frontier.add(pid)
        frontier = next_frontier

    # 2. Direct exact-SHA256 media_fingerprints check in window
    fp = await db[Collections.MEDIA_FINGERPRINTS].find_one(
        {"post_id": post.post_id}, {"_id": 0}
    )
    if fp and fp.get("sha256"):
        same_sha = await (
            db[Collections.MEDIA_FINGERPRINTS]
            .find(
                {
                    "$and": [
                        {"sha256": fp["sha256"]},
                        _window_clause(post.ingested_at, settings.campaign_window_minutes),
                    ]
                },
                {"post_id": 1, "_id": 0},
            )
            .limit(100)
            .to_list(length=100)
        )
        for doc in same_sha:
            if doc.get("post_id"):
                connected.add(str(doc["post_id"]))

    # 3. Substantive caption similarity in window (for text-only or re-encoded video campaigns)
    cur_tokens = _substantive_tokens(post.caption)
    if len(cur_tokens) >= 5:
        recent_posts = await (
            db[Collections.POSTS]
            .find(
                _window_clause(post.ingested_at, settings.campaign_window_minutes),
                {"post_id": 1, "caption": 1, "_id": 0},
            )
            .sort([("ingested_at", ASCENDING)])
            .limit(200)
            .to_list(length=200)
        )
        for rp in recent_posts:
            other_tokens = _substantive_tokens(str(rp.get("caption") or ""))
            if len(other_tokens) < 5:
                continue
            jaccard = len(cur_tokens & other_tokens) / len(cur_tokens | other_tokens)
            if jaccard >= 0.80 and rp.get("post_id"):
                connected.add(str(rp["post_id"]))

    # 4. Merge with any existing CampaignAlert already containing any connected member so late
    #    arrivals always update the single alert anchored to the earliest post.
    existing_alert = await db[Collections.CAMPAIGNS].find_one(
        {"post_ids": {"$in": list(connected)}},
        {"_id": 0},
    )
    if existing_alert:
        if existing_alert.get("anchor_post_id"):
            connected.add(str(existing_alert["anchor_post_id"]))
        for pid in existing_alert.get("post_ids") or []:
            connected.add(str(pid))

    return connected, existing_alert


def compute_campaign_severity(
    verdict_labels: Mapping[str, VerdictLabel],
    platform_types: Sequence[PlatformType],
    distinct_author_count: int,
) -> Literal["low", "medium", "high"]:
    """Compute alert severity; lower to 'low' whenever all resolved members are AUTHENTIC."""
    labels = list(verdict_labels.values())
    if labels and all(lbl is VerdictLabel.AUTHENTIC for lbl in labels):
        return "low"

    has_non_auth = any(
        lbl
        in (
            VerdictLabel.AI_GENERATED,
            VerdictLabel.MANIPULATED,
            VerdictLabel.MISLEADING_CONTEXT,
        )
        for lbl in labels
    )
    if has_non_auth and (len(set(platform_types)) >= 2 or distinct_author_count >= 4):
        return "high"
    return "medium"


def _upsert_campaign_evidence_list(
    existing_evidence: Sequence[Evidence],
    camp_ev: Evidence,
) -> list[Evidence]:
    filtered = [e for e in existing_evidence if e.tool != "campaign"]
    filtered.append(camp_ev)
    return filtered


async def evaluate_and_apply_campaign(
    post: Post,
    current_verdict: Verdict,
    *,
    current_tool_results: Mapping[str, ToolResult],
    current_skipped_tools: Mapping[str, str] | None = None,
    current_cap_dropped_tools: Sequence[str] = (),
    tool_weights: ActiveToolWeights | None = None,
    calibration: CalibrationParams | None = None,
    classifier_backend: ClassifierBackend | None = None,
    db: AsyncDatabase,
    settings: Settings | None = None,
) -> Verdict | None:
    """Detect coordinated cluster, upsert single CampaignAlert, and promote PENDING members."""
    s = settings or get_settings()
    connected_ids, existing_alert = await _discover_connected_post_ids(post, db, s)
    if len(connected_ids) < s.campaign_min_accounts and existing_alert is None:
        return None

    raw_members = await (
        db[Collections.POSTS]
        .find({"post_id": {"$in": list(connected_ids)}}, {"_id": 0})
        .to_list(length=max(len(connected_ids), 50))
    )
    members_by_id = {d["post_id"]: Post.model_validate(d) for d in raw_members}
    members_by_id.setdefault(post.post_id, post)

    # Filter out posts outside the lookback window unless already part of existing_alert
    existing_ids = set(existing_alert.get("post_ids") or []) if existing_alert else set()
    max_span = timedelta(minutes=s.campaign_window_minutes)
    members = sorted(
        [
            m
            for m in members_by_id.values()
            if m.post_id in existing_ids
            or abs(post.ingested_at - m.ingested_at) <= max_span
        ],
        key=lambda p: (p.ingested_at, p.post_id),
    )
    if not members:
        return None

    # Group by distinct author_handle (earliest post timestamp & youngest observed age)
    author_age: dict[str, int] = {}
    author_first_ts: dict[str, datetime] = {}
    for m in members:
        h = m.author_handle
        author_age[h] = min(author_age.get(h, m.account_age_days), m.account_age_days)
        if h not in author_first_ts or m.ingested_at < author_first_ts[h]:
            author_first_ts[h] = m.ingested_at

    distinct_authors = sorted(author_age.keys())
    if len(distinct_authors) < s.campaign_min_accounts and existing_alert is None:
        return None

    young_count = sum(
        1 for age in author_age.values() if age <= s.provenance_young_account_days
    )
    ordered_ts = sorted(author_first_ts.values())
    gaps = [
        max(0.0, (ordered_ts[i + 1] - ordered_ts[i]).total_seconds())
        for i in range(len(ordered_ts) - 1)
    ]
    median_gap = round(float(statistics.median(gaps)), 4) if gaps else None

    by_young = young_count >= s.campaign_min_young_accounts
    by_burst = (
        median_gap is not None
        and len(distinct_authors) >= s.campaign_min_accounts
        and median_gap <= s.campaign_burst_max_median_gap_s
    )
    if not (by_young or by_burst or existing_alert is not None):
        return None

    reasons: list[str] = []
    if by_young:
        reasons.append(
            f"{young_count} young accounts (<= {s.provenance_young_account_days}d)"
        )
    if by_burst and median_gap is not None:
        reasons.append(
            f"synchronized burst (median gap {median_gap:.2f}s <= {s.campaign_burst_max_median_gap_s:.2f}s)"
        )
    if not reasons and existing_alert:
        reasons.append(str(existing_alert.get("coordination_reason") or "linked_to_existing_campaign"))
    coordination_reason = "; ".join(reasons)

    # Anchor strictly to the earliest post in the cluster (or existing alert's anchor)
    anchor_post_id = (
        str(existing_alert["anchor_post_id"])
        if (existing_alert and existing_alert.get("anchor_post_id"))
        else members[0].post_id
    )
    member_post_ids = [m.post_id for m in members]
    platforms = sorted({m.platform_type for m in members}, key=lambda p: p.value)
    cross_platform = len(platforms) >= 2

    # Load existing verdicts for all members
    raw_verdicts = await (
        db[Collections.VERDICTS]
        .find({"post_id": {"$in": member_post_ids}}, {"_id": 0})
        .to_list(length=max(len(member_post_ids), 50))
    )
    verdicts_by_id = {d["post_id"]: Verdict.model_validate(d) for d in raw_verdicts}
    verdicts_by_id[post.post_id] = current_verdict

    verdict_labels: dict[str, VerdictLabel] = {
        pid: v.label for pid, v in verdicts_by_id.items()
    }
    initial_severity = compute_campaign_severity(
        verdict_labels, platforms, len(distinct_authors)
    )

    plat_names = ", ".join(p.value for p in platforms)
    finding_text = (
        f"Coordinated amplification cluster ({anchor_post_id[:8]}): "
        f"{len(distinct_authors)} accounts across [{plat_names}] ({coordination_reason})."
    )

    # Fetch logs in batch for earlier PENDING members that need tool reconstruction
    earlier_pending_ids = [
        pid
        for pid, v in verdicts_by_id.items()
        if pid != post.post_id and v.human_review_state is HumanReviewState.PENDING
    ]
    logs_by_post: dict[str, list[dict[str, Any]]] = {}
    if earlier_pending_ids:
        raw_logs = await (
            db[Collections.AGENT_LOGS]
            .find({"post_id": {"$in": earlier_pending_ids}}, {"_id": 0})
            .to_list(length=500)
        )
        for ld in raw_logs:
            logs_by_post.setdefault(str(ld.get("post_id")), []).append(ld)

    updated_current_verdict: Verdict = current_verdict

    # One-way promotion of PENDING member verdicts (never touches CONFIRMED or OVERRIDDEN)
    for m_post in members:
        m_verdict = verdicts_by_id.get(m_post.post_id)
        if m_verdict is None:
            continue
        if m_verdict.human_review_state is not HumanReviewState.PENDING:
            continue

        if m_post.post_id == post.post_id:
            m_tools = current_tool_results
            m_skipped = current_skipped_tools
            m_cap = current_cap_dropped_tools
            m_clf = classifier_backend
        else:
            m_tools, m_skipped, m_cap = _reconstruct_tools_from_logs(
                logs_by_post.get(m_post.post_id, [])
            )
            m_clf = None

        if m_verdict.label is VerdictLabel.AUTHENTIC:
            # Rule 1: NEVER turn an AUTHENTIC verdict into a non-authentic one.
            new_prio = verdict_engine.compute_priority_score(
                m_post,
                label=VerdictLabel.AUTHENTIC,
                confidence=m_verdict.confidence,
                abstained=False,
                tool_results=m_tools,
                settings=s,
                campaign_severity=initial_severity,
                cross_platform=cross_platform,
            )
            camp_ev = Evidence(
                tool="campaign",
                finding=finding_text,
                weight=0.0,
                note=f"anchor={anchor_post_id[:8]}, authentic_verdict_preserved=true",
            )
            new_verdict = m_verdict.model_copy(
                update={
                    "priority_score": new_prio,
                    "evidence": _upsert_campaign_evidence_list(m_verdict.evidence, camp_ev),
                }
            )
        elif m_verdict.label is VerdictLabel.UNCERTAIN:
            # Rule 2: Only upgrade UNCERTAIN if the member's own intrinsic tool evidence
            # leans non-authentic (enforced inside decide_verdict via intrinsic_z > 0).
            camp_ev = Evidence(
                tool="campaign",
                finding=finding_text,
                weight=0.45,
                note=f"anchor={anchor_post_id[:8]}, severity={initial_severity}",
            )
            recomputed, _ = verdict_engine.decide_verdict(
                m_post,
                m_tools,
                skipped_tools=m_skipped,
                cap_dropped_tools=m_cap,
                tool_weights=tool_weights,
                calibration=calibration,
                settings=s,
                classifier_backend=m_clf,
                campaign_severity=initial_severity,
                cross_platform_campaign=cross_platform,
                extra_coordination_logit=s.campaign_coordination_logit_boost,
                extra_evidence=[camp_ev],
            )
            new_verdict = m_verdict.model_copy(
                update={
                    "label": recomputed.label,
                    "confidence": recomputed.confidence,
                    "priority_score": recomputed.priority_score,
                    "summary": recomputed.summary,
                    "evidence": recomputed.evidence,
                    "abstained": recomputed.abstained,
                    "counterfactual": recomputed.counterfactual,
                }
            )
        else:
            # Non-authentic member: update priority_score with campaign severity & attach evidence
            new_prio = verdict_engine.compute_priority_score(
                m_post,
                label=m_verdict.label,
                confidence=m_verdict.confidence,
                abstained=False,
                tool_results=m_tools,
                settings=s,
                campaign_severity=initial_severity,
                cross_platform=cross_platform,
            )
            camp_ev = Evidence(
                tool="campaign",
                finding=finding_text,
                weight=0.45,
                note=f"anchor={anchor_post_id[:8]}, severity={initial_severity}",
            )
            new_verdict = m_verdict.model_copy(
                update={
                    "priority_score": new_prio,
                    "evidence": _upsert_campaign_evidence_list(m_verdict.evidence, camp_ev),
                }
            )

        update_doc = new_verdict.model_dump(mode="json")
        update_doc.pop("verdict_id", None)
        update_doc.pop("human_review_state", None)
        await db[Collections.VERDICTS].update_one(
            {
                "post_id": m_post.post_id,
                "human_review_state": HumanReviewState.PENDING.value,
            },
            {"$set": update_doc},
        )
        verdicts_by_id[m_post.post_id] = new_verdict
        verdict_labels[m_post.post_id] = new_verdict.label
        if m_post.post_id == post.post_id:
            updated_current_verdict = new_verdict

    final_severity = compute_campaign_severity(
        verdict_labels, platforms, len(distinct_authors)
    )
    # If severity escalated after an early UNCERTAIN member upgraded to non-authentic,
    # refresh priority_score on PENDING members once (still acyclic, no further recursion).
    if final_severity != initial_severity:
        for m_post in members:
            mv = verdicts_by_id.get(m_post.post_id)
            if mv is None or mv.human_review_state is not HumanReviewState.PENDING:
                continue
            m_tools = (
                current_tool_results
                if m_post.post_id == post.post_id
                else _reconstruct_tools_from_logs(logs_by_post.get(m_post.post_id, []))[0]
            )
            refreshed_prio = verdict_engine.compute_priority_score(
                m_post,
                label=mv.label,
                confidence=mv.confidence,
                abstained=mv.abstained,
                tool_results=m_tools,
                settings=s,
                campaign_severity=final_severity,
                cross_platform=cross_platform,
            )
            if refreshed_prio != mv.priority_score:
                mv = mv.model_copy(update={"priority_score": refreshed_prio})
                await db[Collections.VERDICTS].update_one(
                    {
                        "post_id": m_post.post_id,
                        "human_review_state": HumanReviewState.PENDING.value,
                    },
                    {"$set": {"priority_score": refreshed_prio}},
                )
                verdicts_by_id[m_post.post_id] = mv
                if m_post.post_id == post.post_id:
                    updated_current_verdict = mv

    alert = CampaignAlert(
        cluster_id=(
            str(existing_alert["cluster_id"])
            if (existing_alert and existing_alert.get("cluster_id"))
            else new_id()
        ),
        anchor_post_id=anchor_post_id,
        post_ids=member_post_ids,
        author_handles=distinct_authors,
        platform_types=platforms,
        young_account_count=young_count,
        median_gap_s=median_gap,
        verdict_labels=verdict_labels,
        severity=final_severity,
        coordination_reason=coordination_reason,
        first_seen=members[0].ingested_at,
        last_seen=members[-1].ingested_at,
        updated_at=utcnow(),
    )
    alert_doc = alert.model_dump(mode="json")
    default_cluster_id = alert_doc.pop("cluster_id")
    await db[Collections.CAMPAIGNS].update_one(
        {"anchor_post_id": anchor_post_id},
        {
            "$set": alert_doc,
            "$setOnInsert": {"cluster_id": default_cluster_id},
        },
        upsert=True,
    )

    log.info(
        "campaign %s (anchor=%s) -> members=%d authors=%d platforms=%s severity=%s",
        default_cluster_id[:8],
        anchor_post_id[:8],
        len(member_post_ids),
        len(distinct_authors),
        [p.value for p in platforms],
        final_severity,
    )
    return updated_current_verdict

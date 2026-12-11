"""Watcher: background polling loop that picks up NEW posts and runs triage.

For every NEW post:
1. Evaluates triage score + status (TRIAGED_SAFE or INVESTIGATING) using a
   sliding window of recent posts for bot-like timing detection.
2. Atomically transitions the post out of NEW so concurrent ticks cannot
   double-process it.
3. Writes the full triage breakdown as a step-0 ``agent_logs`` row.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from pymongo import ASCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.db import Collections
from app.models import AgentLog, PipelineStatus, Post
from app.triage import TriageConfig, evaluate_triage

log = logging.getLogger("xpose.watcher")


def _window_query(min_dt: datetime, max_dt: datetime, window_s: float) -> dict:
    pad = timedelta(seconds=max(window_s, 0.0))
    lo_dt = min_dt - pad
    hi_dt = max_dt + pad
    # Posts serialized via model_dump(mode="json") store canonical UTC ISO-8601 strings;
    # support both ISO string and native BSON Date documents.
    lo_iso = (lo_dt - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")
    hi_iso = (hi_dt + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$or": [
            {"ingested_at": {"$gte": lo_iso, "$lte": hi_iso}},
            {"ingested_at": {"$gte": lo_dt, "$lte": hi_dt}},
        ]
    }


async def run_once(
    db: AsyncDatabase,
    *,
    config: TriageConfig | None = None,
    batch_size: int = 50,
) -> list[Post]:
    """Poll one batch of NEW posts, triage each, and record step-0 agent_logs."""
    cfg = config or TriageConfig.from_settings()
    cursor = (
        db[Collections.POSTS]
        .find({"pipeline_status": PipelineStatus.NEW.value}, {"_id": 0})
        .sort([("ingested_at", ASCENDING)])
        .limit(batch_size)
    )
    raw_docs = await cursor.to_list(length=batch_size)
    if not raw_docs:
        return []

    batch = [Post.model_validate(d) for d in raw_docs]
    min_dt = min(p.ingested_at for p in batch)
    max_dt = max(p.ingested_at for p in batch)

    recent_docs = await db[Collections.POSTS].find(
        _window_query(min_dt, max_dt, cfg.burst_window_s),
        {"_id": 0},
    ).to_list(length=max(batch_size * 4, 200))
    recent_by_id = {p.post_id: p for p in batch}
    for doc in recent_docs:
        p = Post.model_validate(doc)
        recent_by_id[p.post_id] = p
    recent_posts = list(recent_by_id.values())

    updated: list[Post] = []
    for post in batch:
        decision = evaluate_triage(post, recent_posts, cfg)
        res = await db[Collections.POSTS].update_one(
            {"post_id": post.post_id, "pipeline_status": PipelineStatus.NEW.value},
            {
                "$set": {
                    "triage_score": decision.score,
                    "pipeline_status": decision.status.value,
                }
            },
        )
        if res.modified_count != 1:
            continue

        step0_log = AgentLog(
            post_id=post.post_id,
            step_sequence=0,
            tool_name="triage",
            tool_input={
                "platform_type": post.platform_type.value,
                "media_type": post.media_type.value,
                "account_age_days": post.account_age_days,
                "author_followers": post.author_followers,
                "engagement_count": post.engagement_count,
                "burst_window_s": cfg.burst_window_s,
                "recent_candidates": max(0, len(recent_posts) - 1),
            },
            tool_output=decision.model_dump(mode="json"),
            agent_reasoning=decision.reasoning,
        )
        await db[Collections.AGENT_LOGS].insert_one(step0_log.model_dump(mode="json"))

        triaged = post.model_copy(
            update={"triage_score": decision.score, "pipeline_status": decision.status}
        )
        updated.append(triaged)
        log.info(
            "triaged %s -> %-13s score=%.3f (%s)",
            post.post_id[:8],
            decision.status.value,
            decision.score,
            decision.dominant_signal,
        )
    return updated


async def run_loop(
    db: AsyncDatabase | None = None,
    *,
    config: TriageConfig | None = None,
    poll_interval_s: float = 1.0,
    batch_size: int = 50,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Continuously poll for NEW posts until cancelled or ``stop_event`` is set."""
    target_db = db if db is not None else appdb.get_db()
    cfg = config or TriageConfig.from_settings()
    log.info(
        "Watcher started (poll_interval=%.2fs, batch_size=%d, threshold=%.2f)",
        poll_interval_s,
        batch_size,
        cfg.threshold,
    )
    while stop_event is None or not stop_event.is_set():
        processed_count = 0
        try:
            processed = await run_once(target_db, config=cfg, batch_size=batch_size)
            processed_count = len(processed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep background loop alive across transient DB hiccups
            log.warning("Watcher poll failed (will retry): %s", exc)

        # If we filled a full batch, yield briefly and continue draining before sleeping.
        wait_s = 0.01 if processed_count >= batch_size else poll_interval_s
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=wait_s)
                break
            except TimeoutError:
                continue
        else:
            await asyncio.sleep(wait_s)
    log.info("Watcher stopped")

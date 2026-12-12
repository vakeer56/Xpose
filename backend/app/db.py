"""MongoDB connection management (async PyMongo).

The agent only touches the collections listed in ``Collections``.
Evaluation labels are deliberately absent: only backend/eval/ may touch them.
"""

from __future__ import annotations

import logging

from pymongo import ASCENDING, AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.config import Settings, get_settings

log = logging.getLogger(__name__)


class Collections:
    POSTS = "posts"
    AGENT_LOGS = "agent_logs"
    VERDICTS = "verdicts"
    REVIEWS = "reviews"
    PROVENANCE_EDGES = "provenance_edges"
    MEDIA_FINGERPRINTS = "media_fingerprints"
    TOOL_WEIGHTS = "tool_weights"


_client: AsyncMongoClient | None = None


def get_client(settings: Settings | None = None) -> AsyncMongoClient:
    global _client
    if _client is None:
        s = settings or get_settings()
        _client = AsyncMongoClient(
            s.mongo_uri,
            serverSelectionTimeoutMS=s.mongo_timeout_ms,
            tz_aware=True,
        )
    return _client


def get_db(settings: Settings | None = None) -> AsyncDatabase:
    s = settings or get_settings()
    return get_client(s)[s.mongo_db]


async def ping() -> bool:
    """Return True if MongoDB answers a ping."""
    try:
        await get_client().admin.command("ping")
        return True
    except Exception as exc:  # noqa: BLE001 - health check must never raise
        log.warning("MongoDB ping failed: %s", exc)
        return False


async def ensure_indexes(db: AsyncDatabase | None = None) -> None:
    db = db if db is not None else get_db()
    await db[Collections.POSTS].create_index([("post_id", ASCENDING)], unique=True)
    await db[Collections.POSTS].create_index(
        [("pipeline_status", ASCENDING), ("ingested_at", ASCENDING)]
    )
    await db[Collections.POSTS].create_index([("ingested_at", ASCENDING)])
    await db[Collections.AGENT_LOGS].create_index(
        [("post_id", ASCENDING), ("step_sequence", ASCENDING)], unique=True
    )
    await db[Collections.VERDICTS].create_index([("post_id", ASCENDING)], unique=True)
    await db[Collections.VERDICTS].create_index([("verdict_id", ASCENDING)], unique=True)
    await db[Collections.REVIEWS].create_index([("verdict_id", ASCENDING)])
    await db[Collections.PROVENANCE_EDGES].create_index(
        [("source_post", ASCENDING), ("target_post", ASCENDING)], unique=True
    )
    await db[Collections.MEDIA_FINGERPRINTS].create_index([("post_id", ASCENDING)], unique=True)
    await db[Collections.MEDIA_FINGERPRINTS].create_index(
        [("sha256", ASCENDING), ("ingested_at", ASCENDING)]
    )
    await db[Collections.MEDIA_FINGERPRINTS].create_index(
        [("bands", ASCENDING), ("ingested_at", ASCENDING)]
    )
    await db[Collections.TOOL_WEIGHTS].create_index(
        [("tool", ASCENDING), ("version", ASCENDING)], unique=True
    )


async def close() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None

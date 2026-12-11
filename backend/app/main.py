"""FastAPI entrypoint. Run: ``uv run uvicorn app.main:app --reload`` from backend/."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from app import db, watcher
from app.config import get_settings
from app.models import HealthResponse
from app.triage import TriageConfig

log = logging.getLogger("xpose")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    if await db.ping():
        await db.ensure_indexes()
        log.info("Connected to MongoDB at %s (db=%s)", settings.mongo_uri, settings.mongo_db)
    else:
        log.warning("MongoDB unreachable at %s; starting anyway", settings.mongo_uri)

    stop_event = asyncio.Event()
    watcher_task: asyncio.Task[None] | None = None
    if settings.watcher_enabled:
        watcher_task = asyncio.create_task(
            watcher.run_loop(
                db.get_db(settings),
                config=TriageConfig.from_settings(settings),
                poll_interval_s=settings.watcher_poll_interval_s,
                batch_size=settings.watcher_batch_size,
                stop_event=stop_event,
            ),
            name="xpose-watcher",
        )
    try:
        yield
    finally:
        if watcher_task is not None:
            stop_event.set()
            watcher_task.cancel()
            with suppress(asyncio.CancelledError):
                await watcher_task
        await db.close()


app = FastAPI(title="Xpose", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        db="ok" if await db.ping() else "unavailable",
        llm_provider=get_settings().llm_provider,
    )

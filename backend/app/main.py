"""FastAPI entrypoint. Run: ``uv run uvicorn app.main:app --reload`` from backend/."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import api, db, orchestrator, watcher
from app.config import Settings, get_settings
from app.models import HealthResponse
from app.triage import TriageConfig

log = logging.getLogger("xpose")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    if await db.ping():
        await db.ensure_indexes()
        await db.seed_default_tool_weights()
        log.info("Connected to MongoDB at %s (db=%s)", settings.mongo_uri, settings.mongo_db)
    else:
        log.warning("MongoDB unreachable at %s; starting anyway", settings.mongo_uri)

    stop_event = asyncio.Event()
    bg_tasks: list[asyncio.Task[None]] = []
    if settings.watcher_enabled:
        bg_tasks.append(
            asyncio.create_task(
                watcher.run_loop(
                    db.get_db(settings),
                    config=TriageConfig.from_settings(settings),
                    poll_interval_s=settings.watcher_poll_interval_s,
                    batch_size=settings.watcher_batch_size,
                    stop_event=stop_event,
                ),
                name="xpose-watcher",
            )
        )
    if settings.orchestrator_enabled:
        bg_tasks.append(
            asyncio.create_task(
                orchestrator.run_loop(
                    db.get_db(settings),
                    settings=settings,
                    poll_interval_s=settings.orchestrator_poll_interval_s,
                    batch_size=settings.orchestrator_batch_size,
                    stop_event=stop_event,
                ),
                name="xpose-orchestrator",
            )
        )
    try:
        yield
    finally:
        stop_event.set()
        for task in bg_tasks:
            task.cancel()
        for task in bg_tasks:
            with suppress(asyncio.CancelledError):
                await task
        await db.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    application = FastAPI(title="Xpose", version="0.1.0", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
        allow_headers=["Accept", "Content-Type", "Cache-Control", "Last-Event-ID"],
    )
    application.include_router(api.router)

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            db="ok" if await db.ping() else "unavailable",
            llm_provider=get_settings().llm_provider,
        )

    return application


app = create_app()

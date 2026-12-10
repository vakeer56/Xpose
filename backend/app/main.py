"""FastAPI entrypoint. Run: ``uv run uvicorn app.main:app --reload`` from backend/."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import db
from app.config import get_settings
from app.models import HealthResponse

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
    yield
    await db.close()


app = FastAPI(title="Xpose", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        db="ok" if await db.ping() else "unavailable",
        llm_provider=get_settings().llm_provider,
    )

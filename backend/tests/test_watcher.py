from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import ExifTags, Image, PngImagePlugin
from pymongo import AsyncMongoClient

from app import db as appdb
from app import watcher
from app.db import Collections
from app.models import AgentLog, MediaType, PipelineStatus, PlatformType, Post
from app.triage import TriageConfig

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_watcher"
BASE_TIME = datetime(2026, 12, 11, 9, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------- fake async DB for unit tests
@dataclass
class _UpdateResult:
    modified_count: int


class _FakeCursor:
    def __init__(self, docs: list[dict]):
        self._docs = docs

    def sort(self, keys):
        field, _direction = keys[0]
        self._docs = sorted(self._docs, key=lambda d: d[field])
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length=None):
        return list(self._docs if length is None else self._docs[:length])


class _FakeCollection:
    def __init__(self):
        self.docs: list[dict] = []

    def find(self, query: dict, _proj: dict | None = None):
        matched = [dict(d) for d in self.docs if _matches(d, query)]
        return _FakeCursor(matched)

    async def insert_one(self, doc: dict):
        self.docs.append(dict(doc))

    async def update_one(self, filt: dict, update: dict) -> _UpdateResult:
        for d in self.docs:
            if _matches(d, filt):
                d.update(update.get("$set", {}))
                return _UpdateResult(modified_count=1)
        return _UpdateResult(modified_count=0)


def _matches(doc: dict, query: dict) -> bool:
    for k, v in query.items():
        if k == "$or":
            if not any(_matches(doc, sub) for sub in v):
                return False
        elif isinstance(v, dict):
            val = doc.get(k)
            if not isinstance(val, type(next(iter(v.values())))):
                return False
            if "$gte" in v and not (val >= v["$gte"]):
                return False
            if "$lte" in v and not (val <= v["$lte"]):
                return False
        elif doc.get(k) != v:
            return False
    return True


class _FakeDB(dict):
    def __missing__(self, key):
        self[key] = _FakeCollection()
        return self[key]


def _make_camera_jpeg(path: Path) -> Path:
    img = Image.new("RGB", (1200, 900), (30, 90, 150))
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Sony"
    exif[ExifTags.Base.Model] = "A7IV"
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def _make_ai_png(path: Path) -> Path:
    img = Image.new("RGB", (1024, 1024), (220, 40, 90))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "Stable Diffusion XL")
    img.save(path, format="PNG", pnginfo=meta)
    return path


def test_watcher_run_once_updates_status_writes_step0_log_and_is_idempotent(tmp_path):
    fake_db = _FakeDB()
    cam = _make_camera_jpeg(tmp_path / "cam.jpg")
    ai = _make_ai_png(tmp_path / "ai.png")

    safe_post = Post(
        post_id="safe1",
        platform_type=PlatformType.SOCIAL,
        author_handle="@trusted_photog",
        author_followers=2_500,
        account_age_days=800,
        caption="Golden hour in the hills",
        media_type=MediaType.IMAGE,
        media_path=str(cam),
        engagement_count=20,
        ingested_at=BASE_TIME,
    )
    risky_post = Post(
        post_id="risk1",
        platform_type=PlatformType.MESSAGING,
        author_handle="@new_drop",
        author_followers=4,
        account_age_days=1,
        caption="BREAKING: leaked photo!!",
        media_type=MediaType.IMAGE,
        media_path=str(ai),
        engagement_count=15,
        ingested_at=BASE_TIME + timedelta(seconds=2),
    )

    async def scenario():
        await fake_db[Collections.POSTS].insert_one(safe_post.model_dump(mode="json"))
        await fake_db[Collections.POSTS].insert_one(risky_post.model_dump(mode="json"))

        first = await watcher.run_once(fake_db, config=TriageConfig())
        assert [p.post_id for p in first] == ["safe1", "risk1"]
        by_id = {p.post_id: p for p in first}
        assert by_id["safe1"].pipeline_status is PipelineStatus.TRIAGED_SAFE
        assert by_id["risk1"].pipeline_status is PipelineStatus.INVESTIGATING
        assert by_id["safe1"].triage_score is not None and by_id["safe1"].triage_score < 0.38
        assert by_id["risk1"].triage_score is not None and by_id["risk1"].triage_score >= 0.38

        # Verify step-0 agent_logs rows contain validated breakdowns
        logs = fake_db[Collections.AGENT_LOGS].docs
        assert len(logs) == 2
        for raw_log in logs:
            parsed = AgentLog.model_validate(raw_log)
            assert parsed.step_sequence == 0
            assert parsed.tool_name == "triage"
            assert "breakdown" in parsed.tool_output
            assert "safeguard_floor" in parsed.tool_output

        # Second poll finds nothing NEW and writes zero duplicate logs
        second = await watcher.run_once(fake_db, config=TriageConfig())
        assert second == []
        assert len(fake_db[Collections.AGENT_LOGS].docs) == 2

    asyncio.run(scenario())


async def _live_mongo_scenario(tmp_path: Path) -> str:
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"

    stop_event = asyncio.Event()
    loop_task: asyncio.Task[None] | None = None
    try:
        await client.drop_database(TEST_DB)
        db = client[TEST_DB]
        await appdb.ensure_indexes(db)

        # Start background watcher loop BEFORE inserting posts (no manual trigger!)
        loop_task = asyncio.create_task(
            watcher.run_loop(
                db,
                config=TriageConfig(),
                poll_interval_s=0.05,
                batch_size=10,
                stop_event=stop_event,
            )
        )

        cam = _make_camera_jpeg(tmp_path / "cam.jpg")
        camp_img = _make_ai_png(tmp_path / "camp.png")

        posts = [
            Post(
                post_id="calm_text",
                platform_type=PlatformType.SOCIAL,
                author_handle="@reader_one",
                author_followers=900,
                account_age_days=500,
                caption="Quiet Sunday morning coffee",
                media_type=MediaType.TEXT,
                engagement_count=6,
                ingested_at=BASE_TIME,
            ),
            Post(
                post_id="calm_cam",
                platform_type=PlatformType.SOCIAL,
                author_handle="@hiking_club",
                author_followers=1_500,
                account_age_days=700,
                caption="Trail conditions look great today",
                media_type=MediaType.IMAGE,
                media_path=str(cam),
                engagement_count=18,
                ingested_at=BASE_TIME + timedelta(seconds=5),
            ),
            # Coordinated campaign burst across platform types
            Post(
                post_id="camp_1",
                platform_type=PlatformType.SOCIAL,
                author_handle="@bot_alpha",
                author_followers=10,
                account_age_days=1,
                caption="BREAKING: share before it is deleted",
                media_type=MediaType.IMAGE,
                media_path=str(camp_img),
                engagement_count=8,
                ingested_at=BASE_TIME + timedelta(seconds=10),
            ),
            Post(
                post_id="camp_2",
                platform_type=PlatformType.MESSAGING,
                author_handle="@bot_beta",
                author_followers=6,
                account_age_days=2,
                caption="BREAKING: share before it is deleted",
                media_type=MediaType.IMAGE,
                media_path=str(camp_img),
                engagement_count=5,
                ingested_at=BASE_TIME + timedelta(seconds=11),
            ),
        ]

        for p in posts:
            await db[Collections.POSTS].insert_one(p.model_dump(mode="json"))

        # Wait up to 3s for background loop to pick up all 4 posts automatically
        for _ in range(60):
            remaining = await db[Collections.POSTS].count_documents(
                {"pipeline_status": PipelineStatus.NEW.value}
            )
            if remaining == 0:
                break
            await asyncio.sleep(0.05)

        docs = await db[Collections.POSTS].find({}, {"_id": 0}).to_list(length=10)
        by_id = {d["post_id"]: Post.model_validate(d) for d in docs}
        assert set(by_id) == {"calm_text", "calm_cam", "camp_1", "camp_2"}
        assert by_id["calm_text"].pipeline_status is PipelineStatus.TRIAGED_SAFE
        assert by_id["calm_cam"].pipeline_status is PipelineStatus.TRIAGED_SAFE
        assert by_id["camp_1"].pipeline_status is PipelineStatus.INVESTIGATING
        assert by_id["camp_2"].pipeline_status is PipelineStatus.INVESTIGATING
        assert all(p.triage_score is not None for p in by_id.values())

        log_count = await db[Collections.AGENT_LOGS].count_documents(
            {"step_sequence": 0, "tool_name": "triage"}
        )
        assert log_count == 4
        return "ok"
    finally:
        stop_event.set()
        if loop_task is not None:
            loop_task.cancel()
            try:
                await loop_task
            except asyncio.CancelledError:
                pass
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_watcher_loop_auto_picks_up_new_posts_in_mongo(tmp_path):
    if asyncio.run(_live_mongo_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")

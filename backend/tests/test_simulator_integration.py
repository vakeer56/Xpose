"""Integration: simulator against real MongoDB. Skipped if MongoDB is not reachable."""

import asyncio
import random

import pytest
from pymongo import AsyncMongoClient

from app.models import Post
from eval.schemas import GROUND_TRUTH_COLLECTION
from simulator.manifest import load_manifest
from simulator.run import ensure_sim_indexes, plan_feed, stream
from tests.fixtures.placeholders import build_demo

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_sim"
LABEL_FIELDS = {"label", "is_fake", "fake_type", "campaign_id", "generator", "split",
                "source_file"}


async def _nosleep(_):
    return None


async def _scenario(tmp_path):
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"
    try:
        await client.drop_database(TEST_DB)
        db = client[TEST_DB]
        await ensure_sim_indexes(db)
        events = plan_feed(load_manifest(build_demo(tmp_path / "data")),
                           rng=random.Random(3), pool_size=40, campaign_copies=4)
        await stream(events, db, tmp_path / "feed", interval=0, burst=0, sleep=_nosleep)

        posts = await db.posts.find({}, {"_id": 0}).to_list()
        gts = await db[GROUND_TRUTH_COLLECTION].find({}, {"_id": 0}).to_list()
        assert len(posts) == len(gts) == 18
        for doc in posts:
            assert not set(doc) & LABEL_FIELDS
            Post.model_validate(doc)
        gt = {g["post_id"]: g for g in gts}
        camp = {p["platform_type"] for p in posts if gt[p["post_id"]]["campaign_id"]}
        assert camp == {"social", "messaging", "video"}
        return "ok"
    finally:
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_simulator_streams_into_mongo(tmp_path):
    if asyncio.run(_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")

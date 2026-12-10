"""Integration test against a real MongoDB. Skipped if MongoDB is not reachable."""

import asyncio

import pytest
from pymongo import AsyncMongoClient
from pymongo.errors import DuplicateKeyError

from app import db
from app.models import MediaType, PlatformType, Post

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test"


async def _scenario():
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"
    try:
        await client.drop_database(TEST_DB)
        tdb = client[TEST_DB]
        await db.ensure_indexes(tdb)
        post = Post(platform_type=PlatformType.VIDEO, author_handle="@a", author_followers=1,
                    account_age_days=1, media_type=MediaType.VIDEO)
        await tdb[db.Collections.POSTS].insert_one(post.model_dump(mode="json"))
        got = await tdb[db.Collections.POSTS].find_one({"post_id": post.post_id}, {"_id": 0})
        assert Post.model_validate(got).post_id == post.post_id
        with pytest.raises(DuplicateKeyError):
            await tdb[db.Collections.POSTS].insert_one(post.model_dump(mode="json"))
        return "ok"
    finally:
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_mongo_roundtrip_and_indexes():
    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")

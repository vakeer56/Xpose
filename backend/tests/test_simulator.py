import asyncio
import random
import uuid
from collections import Counter
from pathlib import Path

import pytest

from app.models import PlatformType, Post
from eval.schemas import GROUND_TRUTH_COLLECTION
from simulator.identities import AccountFactory
from simulator.manifest import PLATFORMS_FOR_MEDIA, load_manifest
from simulator.run import plan_feed, reset, stream
from tests.fixtures.placeholders import build_demo

LABEL_FIELDS = {"label", "is_fake", "fake_type", "campaign_id", "generator", "split",
                "source_file"}


def plan(manifest, seed=7, copies=4, pool=50):
    return plan_feed(load_manifest(manifest), rng=random.Random(seed), pool_size=pool,
                     campaign_copies=copies)


@pytest.fixture
def demo(tmp_path) -> Path:
    return build_demo(tmp_path / "data")


# ---------------------------------------------------------------- in-memory db
class FakeCollection:
    def __init__(self):
        self.docs: list[dict] = []

    async def insert_one(self, doc):
        self.docs.append(dict(doc))

    async def delete_many(self, _q):
        self.docs.clear()


class FakeDB(dict):
    def __missing__(self, key):
        self[key] = FakeCollection()
        return self[key]


async def _nosleep(_):
    return None


def run_stream(events, feed_dir, limit=None):
    db = FakeDB()
    posts = asyncio.run(stream(events, db, feed_dir, interval=0, burst=0, limit=limit,
                               sleep=_nosleep))
    return db, posts


# ---------------------------------------------------------------- planning
def test_plan_counts_and_determinism(demo):
    events = plan(demo)
    # 13 standalone... 11 standalone rows + camp-A (4 copies) + camp-B (3 rows)
    assert sum(len(e.posts) for e in events) == 11 + 4 + 3
    assert [p.account.handle for e in events for p in e.posts] == \
           [p.account.handle for e in plan(demo) for p in e.posts]
    assert [p.account.handle for e in events for p in e.posts] != \
           [p.account.handle for e in plan(demo, seed=8) for p in e.posts]


def test_single_row_campaign_copies_rotate_fitting_platforms(demo):
    camp = next(e for e in plan(demo, copies=5) if e.campaign_id == "camp-A")
    assert len(camp.posts) == 5
    platforms = [p.platform_type for p in camp.posts]
    assert set(platforms) == {PlatformType.SOCIAL, PlatformType.MESSAGING}  # image: no video
    assert all(p in PLATFORMS_FOR_MEDIA[camp.posts[0].row.media_type] for p in platforms)
    assert len({p.row.file for p in camp.posts}) == 1


def test_grouped_campaign_rows_posted_once_each(demo):
    camp = next(e for e in plan(demo) if e.campaign_id == "camp-B")
    assert len(camp.posts) == 3
    assert {p.platform_type for p in camp.posts} == set(PlatformType)


def test_only_campaign_copies_use_fresh_new_accounts(demo):
    events = plan(demo, pool=50)
    campaign_posts = [p for e in events if e.campaign_id for p in e.posts]
    other_posts = [p for e in events if not e.campaign_id for p in e.posts]
    camp_handles = [p.account.handle for p in campaign_posts]
    assert len(set(camp_handles)) == len(camp_handles)  # each copy a fresh account
    assert all(p.account.account_age_days <= 7 and p.account.followers <= 60
               for p in campaign_posts)
    assert not set(camp_handles) & {p.account.handle for p in other_posts}


def test_standalone_fakes_and_authentic_share_account_distribution():
    # Same generator for both -> pool contains new/low-follower accounts too (overlap).
    pool = AccountFactory(random.Random(1)).organic_pool(2000)
    ages = [a.account_age_days for a in pool]
    new_low = [a for a in pool if a.account_age_days <= 7 and a.followers <= 60]
    assert min(ages) <= 7 and max(ages) > 365
    assert len(new_low) > 20  # campaign-like accounts exist organically
    assert len({a.handle for a in pool}) == len(pool)


def test_standalone_posts_draw_from_organic_pool(demo):
    events = plan(demo, pool=5)  # tiny pool -> handles must repeat across labels
    handles = Counter(p.account.handle for e in events if not e.campaign_id for p in e.posts)
    assert len(handles) <= 5


# ---------------------------------------------------------------- streaming
def test_posts_contain_no_label_fields(demo, tmp_path):
    db, posts = run_stream(plan(demo), tmp_path / "feed")
    post_docs = db["posts"].docs
    assert len(post_docs) == len(posts) == 18
    allowed = set(Post.model_fields)
    for doc in post_docs:
        assert set(doc) <= allowed
        assert not set(doc) & LABEL_FIELDS
        assert "fake" not in (doc["media_path"] or "") and "authentic" not in (doc["media_path"] or "")
    gt = db[GROUND_TRUTH_COLLECTION].docs
    assert {g["post_id"] for g in gt} == {d["post_id"] for d in post_docs}


def test_media_copied_byte_identical_with_uuid_names(demo, tmp_path):
    feed = tmp_path / "feed"
    db, posts = run_stream(plan(demo), feed)
    gt = {g["post_id"]: g for g in db[GROUND_TRUTH_COLLECTION].docs}
    for p in posts:
        assert uuid.UUID(hex=p.post_id).version == 4
        if p.media_path is None:
            assert p.media_type.value == "text"
            continue
        copy = Path(p.media_path)
        assert copy.parent == feed and copy.stem == p.post_id
        assert copy.read_bytes() == (demo.parent / gt[p.post_id]["source_file"]).read_bytes()


def test_campaign_appears_across_platform_types(demo, tmp_path):
    db, posts = run_stream(plan(demo), tmp_path / "feed")
    gt = {g["post_id"]: g for g in db[GROUND_TRUTH_COLLECTION].docs}
    by_campaign: dict[str, set[str]] = {}
    for p in posts:
        cid = gt[p.post_id]["campaign_id"]
        if cid:
            by_campaign.setdefault(cid, set()).add(p.platform_type.value)
    assert by_campaign["camp-A"] == {"social", "messaging"}
    assert by_campaign["camp-B"] == {"social", "messaging", "video"}


def test_campaign_is_a_contiguous_burst(demo, tmp_path):
    events = plan(demo)
    sleeps: list[float] = []

    async def rec(s):
        sleeps.append(s)

    asyncio.run(stream(events, FakeDB(), tmp_path / "feed", interval=10, burst=1, sleep=rec))
    assert sleeps.count(10) == len(events) - 1
    assert sleeps.count(1) == sum(len(e.posts) - 1 for e in events)


def test_limit(demo, tmp_path):
    _, posts = run_stream(plan(demo), tmp_path / "feed", limit=3)
    assert len(posts) == 3


def test_reset_clears_collections_and_only_our_feed_files(demo, tmp_path):
    feed = tmp_path / "feed"
    db, posts = run_stream(plan(demo), feed)
    keep = feed / "notes.txt"
    keep.write_text("not ours")
    removed = asyncio.run(reset(db, feed))
    assert removed == sum(1 for p in posts if p.media_path)
    assert db["posts"].docs == [] and db[GROUND_TRUTH_COLLECTION].docs == []
    assert [f.name for f in feed.iterdir()] == ["notes.txt"]

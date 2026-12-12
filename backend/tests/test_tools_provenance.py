from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pymongo import AsyncMongoClient

from app import db as appdb
from app.config import Settings
from app.db import Collections
from app.models import MediaType, PlatformType, Post, ProvenanceRelation
from app.tools import provenance
from app.tools.provenance import bands_8x8, dhash_hex, hamming_distance

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_provenance"
BASE_TIME = datetime(2026, 12, 11, 11, 0, 0, tzinfo=timezone.utc)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- fake DB spy for unit tests
class _SpyCursor:
    def __init__(self, docs: list[dict], collection: "_SpyCollection"):
        self._docs = docs
        self._col = collection

    def sort(self, keys):
        field, _ = keys[0]
        self._docs = sorted(self._docs, key=lambda d: d.get(field, ""))
        return self

    def limit(self, n: int):
        self._col.last_limit = n
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length=None):
        return list(self._docs if length is None else self._docs[:length])


class _SpyCollection:
    def __init__(self):
        self.docs: list[dict] = []
        self.last_query: dict | None = None
        self.last_limit: int | None = None

    def find(self, query: dict, _proj: dict | None = None):
        self.last_query = query
        matched = [dict(d) for d in self.docs if _matches(d, query)]
        return _SpyCursor(matched, self)

    async def update_one(self, filt: dict, update: dict, upsert: bool = False):
        for d in self.docs:
            if _matches(d, filt):
                if "$set" in update:
                    d.update(update["$set"])
                return
        if upsert:
            new_doc = dict(filt)
            new_doc.update(update.get("$set", {}))
            new_doc.update(update.get("$setOnInsert", {}))
            self.docs.append(new_doc)


def _matches(doc: dict, query: dict) -> bool:
    for k, v in query.items():
        if k == "$and":
            if not all(_matches(doc, sub) for sub in v):
                return False
        elif k == "$or":
            if not any(_matches(doc, sub) for sub in v):
                return False
        elif isinstance(v, dict):
            val = doc.get(k)
            if "$ne" in v and val == v["$ne"]:
                return False
            if "$in" in v:
                targets = set(v["$in"])
                if isinstance(val, list):
                    if not (set(val) & targets):
                        return False
                elif val not in targets:
                    return False
            if "$gte" in v:
                if not isinstance(val, type(v["$gte"])) or not (val >= v["$gte"]):
                    return False
            if "$lte" in v:
                if not isinstance(val, type(v["$lte"])) or not (val <= v["$lte"]):
                    return False
        elif doc.get(k) != v:
            return False
    return True


class _SpyDB(dict):
    def __missing__(self, key):
        self[key] = _SpyCollection()
        return self[key]


def write_patterned_image(path: Path, *, tamper: bool = False) -> Path:
    """Create a rich gradient+shapes scene; ``tamper=True`` alters a localized patch (3<=d<=7)."""
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    r = 40 + 180 * (xx / 255.0)
    g = 50 + 160 * (yy / 255.0)
    b = 90 + 80 * np.sin(xx / 20.0) * np.cos(yy / 20.0)
    arr = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 120, 140), fill=(220, 200, 60))
    if tamper:
        # Localized spliced overlay alters a handful of dHash cells (3 <= d <= 7)
        draw.rectangle((145, 95, 205, 155), fill=(15, 15, 240))
    img.save(path, format="PNG")
    return path


def test_8x8_banding_guarantees_overlap_up_to_7_bit_flips():
    base = "a3f0591c7b2e4d81"
    assert len(bands_8x8(base)) == 8
    # Flip 1 bit in each of 7 different bytes (worst-case d=7): 8th byte MUST still match
    val = int(base, 16)
    for k in range(1, 8):
        flipped = val
        for byte_idx in range(k):
            flipped ^= 1 << (byte_idx * 8)
        cand = f"{flipped:016x}"
        assert hamming_distance(base, cand) == k
        assert set(bands_8x8(base)) & set(bands_8x8(cand)), f"missed overlap at d={k}"


def test_authentic_first_seen_and_benign_reshare_stay_neutral(tmp_path):
    db = _SpyDB()
    settings = Settings(_env_file=None, provenance_max_candidates=42)
    img_path = write_patterned_image(tmp_path / "sunset.png")

    p1 = Post(
        post_id="orig_auth",
        platform_type=PlatformType.SOCIAL,
        author_handle="@alice_established",
        author_followers=900,
        account_age_days=600,
        caption="Beautiful sunset over the harbor pier this evening",
        media_path=str(img_path),
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME,
    )
    p2 = Post(
        post_id="reshare_auth",
        platform_type=PlatformType.MESSAGING,
        author_handle="@bob_established",
        author_followers=450,
        account_age_days=500,
        caption="Forwarding this beautiful harbor pier sunset!",
        media_path=str(img_path),
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME + timedelta(minutes=5),
    )

    r1 = run(provenance.run(p1, db=db, settings=settings))
    assert r1.score == 0.50 and r1.reliability == pytest.approx(0.15)
    assert r1.details["first_seen"] is True
    # Verify bounded indexed lookup was enforced
    assert db[Collections.MEDIA_FINGERPRINTS].last_limit == 42

    r2 = run(provenance.run(p2, db=db, settings=settings))
    # Authentic reshare must NOT receive a high fake score on its own
    assert r2.score == 0.50
    assert r2.reliability == pytest.approx(0.25)
    assert r2.details["duplicate_count"] == 1
    assert r2.details["campaign_signal"] is True
    assert len(db[Collections.PROVENANCE_EDGES].docs) == 1
    assert db[Collections.PROVENANCE_EDGES].docs[0]["relation"] == ProvenanceRelation.DUPLICATE.value


def test_planted_edited_copy_and_conflicting_caption_and_young_campaign_score_high(tmp_path):
    db = _SpyDB()
    settings = Settings(_env_file=None)
    orig_img = write_patterned_image(tmp_path / "orig.png", tamper=False)
    tampered_img = write_patterned_image(tmp_path / "tampered.png", tamper=True)

    dist = hamming_distance(
        dhash_hex(Image.open(orig_img)),
        dhash_hex(Image.open(tampered_img)),
    )
    assert 3 <= dist <= 7, f"expected edited-copy distance in 3..7, got {dist}"

    # 1. Seed original authentic post
    p_orig = Post(
        post_id="p_orig",
        platform_type=PlatformType.SOCIAL,
        author_handle="@archive_journal",
        author_followers=5000,
        account_age_days=1200,
        caption="2019 monsoon cleanup along southern river valley",
        media_path=str(orig_img),
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME,
    )
    run(provenance.run(p_orig, db=db, settings=settings))

    # 2. Planted edited/tampered derivative (3 <= d <= 7) -> high score
    p_edited = Post(
        post_id="p_edited",
        platform_type=PlatformType.SOCIAL,
        author_handle="@manipulator",
        author_followers=300,
        account_age_days=200,
        caption="2019 monsoon cleanup along southern river valley",
        media_path=str(tampered_img),
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME + timedelta(minutes=2),
    )
    r_edit = run(provenance.run(p_edited, db=db, settings=settings))
    assert r_edit.score == pytest.approx(0.80)
    assert r_edit.reliability == pytest.approx(0.78)
    assert r_edit.details["edited_copy_count"] == 1

    # 3. Same unmodified photo reused with a conflicting caption -> high score
    p_recontext = Post(
        post_id="p_recontext",
        platform_type=PlatformType.SOCIAL,
        author_handle="@rumor_mill",
        author_followers=800,
        account_age_days=400,
        caption="BREAKING: chemical plant explosion today in downtown capital",
        media_path=str(orig_img),
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME + timedelta(minutes=3),
    )
    r_conflict = run(provenance.run(p_recontext, db=db, settings=settings))
    assert r_conflict.score == pytest.approx(0.78)
    assert r_conflict.reliability == pytest.approx(0.75)
    assert "p_orig" in r_conflict.details["conflicting_caption_posts"]

    # 4. Coordinated campaign of 3 young accounts pushing identical media
    db_camp = _SpyDB()
    camp_img = write_patterned_image(tmp_path / "camp.png")
    scores = []
    for idx, plat in enumerate((PlatformType.SOCIAL, PlatformType.MESSAGING, PlatformType.SOCIAL)):
        p_c = Post(
            post_id=f"camp_{idx}",
            platform_type=plat,
            author_handle=f"@fresh_bot_{idx}",
            author_followers=12,
            account_age_days=2,
            caption="Share this urgent announcement everywhere",
            media_path=str(camp_img),
            media_type=MediaType.IMAGE,
            ingested_at=BASE_TIME + timedelta(seconds=idx),
        )
        scores.append(run(provenance.run(p_c, db=db_camp, settings=settings)))

    assert scores[0].score == 0.50  # first seen
    assert scores[1].score == 0.50  # only 2 young accounts so far -> neutral + campaign_signal
    assert scores[1].details["campaign_signal"] is True
    assert scores[2].score == pytest.approx(0.76)  # 3 young accounts -> high score!
    assert scores[2].details["young_account_count"] == 3


async def _mongo_provenance_scenario(tmp_path: Path) -> str:
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"

    try:
        await client.drop_database(TEST_DB)
        db = client[TEST_DB]
        await appdb.ensure_indexes(db)

        orig = write_patterned_image(tmp_path / "m_orig.png", tamper=False)
        edited = write_patterned_image(tmp_path / "m_edit.png", tamper=True)

        p1 = Post(
            post_id="m1",
            platform_type=PlatformType.SOCIAL,
            author_handle="@orig",
            author_followers=500,
            account_age_days=300,
            caption="Original scene",
            media_path=str(orig),
            media_type=MediaType.IMAGE,
            ingested_at=BASE_TIME,
        )
        p2 = Post(
            post_id="m2",
            platform_type=PlatformType.MESSAGING,
            author_handle="@editor",
            author_followers=100,
            account_age_days=100,
            caption="Original scene",
            media_path=str(edited),
            media_type=MediaType.IMAGE,
            ingested_at=BASE_TIME + timedelta(seconds=10),
        )

        await provenance.run(p1, db=db)
        res2 = await provenance.run(p2, db=db)
        assert res2.score == pytest.approx(0.80)

        edges = await db[Collections.PROVENANCE_EDGES].find({}, {"_id": 0}).to_list(length=10)
        assert len(edges) == 1
        assert edges[0]["source_post"] == "m1"
        assert edges[0]["target_post"] == "m2"
        assert edges[0]["relation"] == ProvenanceRelation.EDITED_COPY.value
        return "ok"
    finally:
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_provenance_indexed_lookup_in_mongo(tmp_path):
    if run(_mongo_provenance_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")

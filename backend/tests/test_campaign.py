from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from pymongo import AsyncMongoClient

from app import db as appdb
from app import orchestrator
from app.config import REPO_ROOT, Settings
from app.db import Collections
from app.models import (
    CampaignAlert,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    ToolResult,
    VerdictLabel,
)
from app.verdict import compute_harm_potential, compute_priority_score

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_campaign"
BASE_TIME = datetime(2026, 12, 13, 5, 0, 0, tzinfo=timezone.utc)
DEFAULT_FACTS = REPO_ROOT / "data" / "trusted_facts.json"


def run(coro):
    return asyncio.run(coro)


def _write_authentic_camera_photo(path: Path) -> Path:
    """Clean camera EXIF + natural sensor noise so metadata & mock classifier both score authentic."""
    rng = np.random.default_rng(101)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    base = np.stack(
        [
            85.0 + 40.0 * np.sin(xx / 11.0),
            110.0 + 35.0 * np.cos(yy / 9.0),
            135.0 + 30.0 * np.sin((xx + yy) / 13.0),
        ],
        axis=-1,
    )
    noisy = np.clip(base + rng.normal(0.0, 15.0, size=base.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy, mode="RGB")

    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Canon"
    exif[ExifTags.Base.Model] = "EOS R6"
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    ifd[36867] = "2026:12:12 10:30:00"
    ifd[33437] = (28, 10)
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def _write_borderline_synthetic_image(path: Path) -> Path:
    """Stripped-EXIF image with moderate smoothness so early solo posts land in UNCERTAIN
    with positive intrinsic fake lean (0.50 < P < 0.58) before campaign coordination forms."""
    rng = np.random.default_rng(202)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    base = np.stack(
        [
            60.0 + 140.0 * (xx / 128.0),
            80.0 + 110.0 * (yy / 128.0),
            170.0 - 90.0 * (xx / 128.0),
        ],
        axis=-1,
    )
    # Mild grain gives mock classifier ~0.63 with reliability=0.65 -> intrinsic P ~ 0.57 (UNCERTAIN)
    mild = np.clip(base + rng.normal(0.0, 0.7, size=base.shape), 0, 255).astype(np.uint8)
    Image.fromarray(mild, mode="RGB").save(path, format="PNG")
    return path


def test_deterministic_harm_potential_and_priority_score():
    settings = Settings(_env_file=None)
    low_harm_post = Post(
        platform_type=PlatformType.SOCIAL,
        author_handle="@casual",
        author_followers=500,
        account_age_days=400,
        caption="Afternoon tea in the backyard garden",
        media_type=MediaType.TEXT,
        engagement_count=5,
    )
    high_harm_post = Post(
        platform_type=PlatformType.MESSAGING,
        author_handle="@viral",
        author_followers=40,
        account_age_days=5,
        caption="Central bank froze withdrawals and polling stations cancelled after dam collapsed!",
        media_type=MediaType.VIDEO,
        engagement_count=600,
    )

    h_low, cats_low = compute_harm_potential(low_harm_post, {}, settings)
    h_high, cats_high = compute_harm_potential(
        high_harm_post, {}, settings, campaign_severity="high", cross_platform=True
    )
    assert cats_low == [] and h_low < 0.15
    assert set(cats_high) >= {"financial", "civic", "emergency"}
    assert h_high > 0.85

    p_auth = compute_priority_score(
        low_harm_post,
        label=VerdictLabel.AUTHENTIC,
        confidence=0.88,
        abstained=False,
        settings=settings,
    )
    p_fake_solo = compute_priority_score(
        high_harm_post,
        label=VerdictLabel.MISLEADING_CONTEXT,
        confidence=0.82,
        abstained=False,
        settings=settings,
    )
    p_fake_camp = compute_priority_score(
        high_harm_post,
        label=VerdictLabel.MISLEADING_CONTEXT,
        confidence=0.82,
        abstained=False,
        settings=settings,
        campaign_severity="high",
        cross_platform=True,
    )
    assert p_auth <= 0.15
    assert p_fake_camp > p_fake_solo > 0.60


async def _mongo_campaign_lifecycle_scenario(tmp_path: Path) -> str:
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
        await appdb.seed_default_tool_weights(db)

        settings = Settings(
            _env_file=None,
            trusted_facts_path=DEFAULT_FACTS,
            calibration_path=tmp_path / "no_cal.json",
        )
        borderline_img = _write_borderline_synthetic_image(tmp_path / "camp_fake.png")

        # 1. Insert Posts 0 and 1 (only 2 young accounts so far -> below 3-account campaign threshold)
        for idx, plat in enumerate((PlatformType.SOCIAL, PlatformType.MESSAGING)):
            p = Post(
                post_id=f"cf_{idx}",
                platform_type=plat,
                author_handle=f"@young_bot_{idx}",
                author_followers=10,
                account_age_days=2,
                caption="",
                media_path=str(borderline_img),
                media_type=MediaType.IMAGE,
                engagement_count=30,
                pipeline_status=PipelineStatus.INVESTIGATING,
                ingested_at=BASE_TIME + timedelta(seconds=idx),
            )
            await db[Collections.POSTS].insert_one(p.model_dump(mode="json"))

        early_res = await orchestrator.run_once(db, settings=settings)
        assert len(early_res) == 2
        # Both started as UNCERTAIN (intrinsic non-authentic lean, but < 0.58 solo)
        v0_early = await db[Collections.VERDICTS].find_one({"post_id": "cf_0"}, {"_id": 0})
        v1_early = await db[Collections.VERDICTS].find_one({"post_id": "cf_1"}, {"_id": 0})
        assert v0_early["label"] == VerdictLabel.UNCERTAIN.value
        assert v1_early["label"] == VerdictLabel.UNCERTAIN.value
        assert await db[Collections.CAMPAIGNS].count_documents({}) == 0

        # Simulate a human reviewer overriding cf_0 to CONFIRMED before cf_2 arrives;
        # cf_1 remains PENDING so only cf_1 may be retroactively promoted!
        await db[Collections.VERDICTS].update_one(
            {"post_id": "cf_0"},
            {"$set": {"human_review_state": HumanReviewState.CONFIRMED.value}},
        )

        # 2. Posts 2 and 3 arrive across video/social from 2 more young accounts -> 4-account campaign!
        for idx, plat in ((2, PlatformType.SOCIAL), (3, PlatformType.MESSAGING)):
            p = Post(
                post_id=f"cf_{idx}",
                platform_type=plat,
                author_handle=f"@young_bot_{idx}",
                author_followers=12,
                account_age_days=3,
                caption="",
                media_path=str(borderline_img),
                media_type=MediaType.IMAGE,
                engagement_count=35,
                pipeline_status=PipelineStatus.INVESTIGATING,
                ingested_at=BASE_TIME + timedelta(seconds=idx),
            )
            await db[Collections.POSTS].insert_one(p.model_dump(mode="json"))

        burst_res = await orchestrator.run_once(db, settings=settings)
        assert len(burst_res) == 2

        alerts = await db[Collections.CAMPAIGNS].find({}, {"_id": 0}).to_list(10)
        assert len(alerts) == 1
        alert1 = CampaignAlert.model_validate(alerts[0])
        assert alert1.anchor_post_id == "cf_0"  # anchored to earliest post
        assert set(alert1.post_ids) == {"cf_0", "cf_1", "cf_2", "cf_3"}
        assert set(alert1.platform_types) == {PlatformType.SOCIAL, PlatformType.MESSAGING}
        assert alert1.severity == "high"

        # cf_0 (CONFIRMED by human) was untouched; cf_1 (PENDING, intrinsic fake lean) upgraded!
        v0_after = await db[Collections.VERDICTS].find_one({"post_id": "cf_0"}, {"_id": 0})
        v1_after = await db[Collections.VERDICTS].find_one({"post_id": "cf_1"}, {"_id": 0})
        assert v0_after["label"] == VerdictLabel.UNCERTAIN.value
        assert v1_after["label"] == VerdictLabel.AI_GENERATED.value
        assert v1_after["priority_score"] > v1_early["priority_score"]

        # 3. Late 5th arrival (+25 min) updates the EXACT SAME campaign alert (still 1 doc!)
        p_late = Post(
            post_id="cf_4",
            platform_type=PlatformType.SOCIAL,
            author_handle="@young_bot_4",
            author_followers=7,
            account_age_days=1,
            caption="",
            media_path=str(borderline_img),
            media_type=MediaType.IMAGE,
            engagement_count=20,
            pipeline_status=PipelineStatus.INVESTIGATING,
            ingested_at=BASE_TIME + timedelta(minutes=25),
        )
        await db[Collections.POSTS].insert_one(p_late.model_dump(mode="json"))
        await orchestrator.run_once(db, settings=settings)

        alerts_after_late = await db[Collections.CAMPAIGNS].find({}, {"_id": 0}).to_list(10)
        assert len(alerts_after_late) == 1
        alert2 = CampaignAlert.model_validate(alerts_after_late[0])
        assert alert2.cluster_id == alert1.cluster_id
        assert alert2.anchor_post_id == "cf_0"
        assert "cf_4" in alert2.post_ids
        assert "cf_4" in alert2.verdict_labels
        return "ok"
    finally:
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_campaign_alert_anchored_to_earliest_post_and_retroactive_pending_promotion(tmp_path):
    if run(_mongo_campaign_lifecycle_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")


async def _mongo_authentic_burst_and_organic_pace_scenario(tmp_path: Path) -> str:
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"

    db_name = TEST_DB + "_auth_and_organic"
    try:
        await client.drop_database(db_name)
        db = client[db_name]
        await appdb.ensure_indexes(db)
        await appdb.seed_default_tool_weights(db)

        settings = Settings(
            _env_file=None,
            trusted_facts_path=DEFAULT_FACTS,
            calibration_path=tmp_path / "no_cal.json",
        )

        # PART A: Coordinated burst (1.0s apart, 4 young accounts) of GENUINELY AUTHENTIC photos
        #         MUST stay AUTHENTIC across all 4 posts, with CampaignAlert.severity == "low"!
        auth_photo = _write_authentic_camera_photo(tmp_path / "real_cam_A.jpg")
        for idx in range(4):
            p = Post(
                post_id=f"auth_burst_{idx}",
                platform_type=PlatformType.SOCIAL if idx % 2 == 0 else PlatformType.MESSAGING,
                author_handle=f"@new_fan_{idx}",
                author_followers=15,
                account_age_days=2,
                caption="",
                media_path=str(auth_photo),
                media_type=MediaType.IMAGE,
                engagement_count=12,
                pipeline_status=PipelineStatus.INVESTIGATING,
                ingested_at=BASE_TIME + timedelta(seconds=idx),
            )
            await db[Collections.POSTS].insert_one(p.model_dump(mode="json"))

        await orchestrator.run_once(db, settings=settings)

        for idx in range(4):
            vd = await db[Collections.VERDICTS].find_one(
                {"post_id": f"auth_burst_{idx}"}, {"_id": 0}
            )
            assert vd is not None
            assert vd["label"] == VerdictLabel.AUTHENTIC.value, vd

        alerts = await db[Collections.CAMPAIGNS].find({}, {"_id": 0}).to_list(10)
        assert len(alerts) == 1
        auth_alert = CampaignAlert.model_validate(alerts[0])
        assert auth_alert.anchor_post_id == "auth_burst_0"
        assert auth_alert.severity == "low"
        assert all(lbl is VerdictLabel.AUTHENTIC for lbl in auth_alert.verdict_labels.values())

        # PART B: 4 established organic accounts resharing another photo at the simulator's
        #         normal SIM_INTERVAL_S = 3.0s pace MUST NOT create a campaign alert!
        organic_photo = _write_authentic_camera_photo(tmp_path / "organic_B.jpg")
        # Make pixels distinct from auth_photo so it forms its own distinct media fingerprint
        Image.fromarray(
            np.flipud(np.asarray(Image.open(organic_photo))), mode="RGB"
        ).save(organic_photo, format="JPEG", exif=Image.open(auth_photo).getexif().tobytes())

        t_org = BASE_TIME + timedelta(hours=3)
        for idx in range(4):
            p_org = Post(
                post_id=f"org_pace_{idx}",
                platform_type=PlatformType.SOCIAL if idx % 2 == 0 else PlatformType.MESSAGING,
                author_handle=f"@veteran_user_{idx}",
                author_followers=950,
                account_age_days=420,
                caption="",
                media_path=str(organic_photo),
                media_type=MediaType.IMAGE,
                engagement_count=18,
                pipeline_status=PipelineStatus.INVESTIGATING,
                # Normal simulator feed timer: 3.0s between posts (> 1.5s burst threshold)
                ingested_at=t_org + timedelta(seconds=3 * idx),
            )
            await db[Collections.POSTS].insert_one(p_org.model_dump(mode="json"))

        await orchestrator.run_once(db, settings=settings)

        # Still only the 1 alert from Part A — organic 3.0s reshares were NOT flagged!
        all_alerts = await db[Collections.CAMPAIGNS].find({}, {"_id": 0}).to_list(10)
        assert len(all_alerts) == 1
        assert all_alerts[0]["anchor_post_id"] == "auth_burst_0"

        # PART C: Coordinated burst of purely neutral posts (zero intrinsic fake lean)
        #         creates a "medium" alert and raises priority_score, but stays UNCERTAIN!
        t_neu = BASE_TIME + timedelta(hours=6)
        for idx in range(3):
            p_neu = Post(
                post_id=f"neu_burst_{idx}",
                platform_type=PlatformType.SOCIAL if idx % 2 == 0 else PlatformType.MESSAGING,
                author_handle=f"@fresh_neutral_{idx}",
                author_followers=5,
                account_age_days=1,
                caption="Unlisted local community bake sale announcement tomorrow afternoon",
                media_type=MediaType.TEXT,
                engagement_count=10,
                pipeline_status=PipelineStatus.INVESTIGATING,
                ingested_at=t_neu + timedelta(seconds=idx),
            )
            await db[Collections.POSTS].insert_one(p_neu.model_dump(mode="json"))

        await orchestrator.run_once(db, settings=settings)
        neu_alert = await db[Collections.CAMPAIGNS].find_one(
            {"anchor_post_id": "neu_burst_0"}, {"_id": 0}
        )
        assert neu_alert is not None
        assert neu_alert["severity"] == "medium"
        for idx in range(3):
            vd = await db[Collections.VERDICTS].find_one(
                {"post_id": f"neu_burst_{idx}"}, {"_id": 0}
            )
            assert vd["label"] == VerdictLabel.UNCERTAIN.value
        return "ok"
    finally:
        await client.drop_database(db_name)
        await client.close()


@pytest.mark.integration
def test_coordinated_authentic_burst_stays_authentic_low_severity_and_organic_3s_pace_not_flagged(
    tmp_path,
):
    if run(_mongo_authentic_burst_and_organic_pace_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")

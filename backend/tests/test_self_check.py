from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.models import MediaType, PipelineStatus, PlatformType, Post, ToolResult, VerdictLabel
from app.tools.classifier import ClassifierPrediction
from app.verdict import decide_verdict

BASE_TIME = datetime(2026, 12, 13, 4, 0, 0, tzinfo=timezone.utc)


def _make_post(media_path: Path | None, media_type: MediaType = MediaType.IMAGE, **kw) -> Post:
    defaults = dict(
        post_id="sc_post",
        platform_type=PlatformType.SOCIAL,
        author_handle="@poster",
        author_followers=500,
        account_age_days=200,
        caption="",
        media_path=str(media_path) if media_path else None,
        media_type=media_type,
        engagement_count=25,
        triage_score=0.45,
        pipeline_status=PipelineStatus.INVESTIGATING,
        ingested_at=BASE_TIME,
    )
    defaults.update(kw)
    return Post(**defaults)


def _write_rgb_png(path: Path, size: tuple[int, int] = (200, 200)) -> Path:
    Image.new("RGB", size, (90, 140, 190)).save(path, format="PNG")
    return path


def _write_mjpg_video(path: Path, size: tuple[int, int] = (200, 200), frames: int = 6) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, size)
    assert writer.isOpened()
    frame = np.full((size[1], size[0], 3), (70, 120, 180), dtype=np.uint8)
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


class _ConstantClassifier:
    """Injectable fake classifier that stays stable across all perturbations."""

    name = "constant_stub"

    def __init__(self, prob_ai: float, reliability: float = 0.80) -> None:
        self._prob = prob_ai
        self._rel = reliability
        self.calls: list[tuple[int, tuple[int, int]]] = []

    def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction:
        self.calls.append((len(frames), frames[0].size))
        return ClassifierPrediction(
            prob_ai=self._prob,
            reliability=self._rel,
            model_name="constant-test",
            signals={"frame_count": len(frames)},
        )


class _FlipOnResizeOrCropClassifier:
    """Injectable fake classifier that flips whenever frame dimensions change (resize/crop)."""

    name = "flip_on_geom"

    def __init__(
        self,
        *,
        baseline_size: tuple[int, int],
        base_prob: float,
        flipped_prob: float,
        reliability: float = 0.85,
    ) -> None:
        self._base_size = baseline_size
        self._base_prob = base_prob
        self._flip_prob = flipped_prob
        self._rel = reliability
        self.calls: list[tuple[int, tuple[int, int]]] = []

    def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction:
        cur_size = frames[0].size
        self.calls.append((len(frames), cur_size))
        prob = self._base_prob if cur_size == self._base_size else self._flip_prob
        return ClassifierPrediction(
            prob_ai=prob,
            reliability=self._rel,
            model_name="flip-geom-test",
            signals={"frame_count": len(frames), "size": list(cur_size)},
        )


def test_stable_perturbation_keeps_fragile_false_for_fake_and_authentic(tmp_path):
    settings = Settings(_env_file=None, calibration_path=tmp_path / "no_cal.json")
    img_path = _write_rgb_png(tmp_path / "img.png", size=(200, 200))

    # 1. Stable AI_GENERATED verdict
    clf_fake = _ConstantClassifier(prob_ai=0.88, reliability=0.82)
    v_fake, _ = decide_verdict(
        _make_post(img_path),
        {
            "metadata": ToolResult(score=0.50, finding="Stripped EXIF.", reliability=0.15),
            "classifier": ToolResult(score=0.88, finding="Synthetic visual.", reliability=0.82),
        },
        settings=settings,
        classifier_backend=clf_fake,
    )
    assert v_fake.label is VerdictLabel.AI_GENERATED
    assert v_fake.fragile is False
    assert v_fake.self_check.ran_perturbation_test is True
    assert len(v_fake.self_check.variants) == 3
    assert v_fake.self_check.flipped_variants == []
    assert v_fake.self_check.confidence_penalty == 0.0

    # 2. Stable AUTHENTIC verdict
    clf_auth = _ConstantClassifier(prob_ai=0.12, reliability=0.80)
    v_auth, _ = decide_verdict(
        _make_post(img_path),
        {
            "metadata": ToolResult(
                score=0.15,
                finding="Camera EXIF.",
                reliability=0.70,
                details={"camera_exif_present": True, "marker_type": "camera_exif"},
            ),
            "classifier": ToolResult(score=0.12, finding="Natural grain.", reliability=0.80),
        },
        settings=settings,
        classifier_backend=clf_auth,
    )
    assert v_auth.label is VerdictLabel.AUTHENTIC
    assert v_auth.fragile is False
    assert v_auth.self_check.ran_perturbation_test is True
    assert v_auth.self_check.flipped_variants == []


def test_flipped_perturbation_keeps_label_sets_fragile_lowers_confidence_and_writes_no_files(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    img_path = _write_rgb_png(tmp_path / "source.png", size=(200, 200))
    files_before = set(tmp_path.rglob("*"))

    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        calibration_path=tmp_path / "no_cal.json",
        self_check_fragile_penalty=0.15,
    )

    # 1. Non-authentic (AI_GENERATED) whose classifier flips from 0.88 -> 0.08 on resize & crop
    stable_clf = _ConstantClassifier(prob_ai=0.88, reliability=0.85)
    flip_clf = _FlipOnResizeOrCropClassifier(
        baseline_size=(200, 200), base_prob=0.88, flipped_prob=0.08, reliability=0.85
    )
    base_tools = {
        "metadata": ToolResult(score=0.50, finding="Stripped EXIF.", reliability=0.15),
        "classifier": ToolResult(score=0.88, finding="Synthetic visual.", reliability=0.85),
    }

    v_stable, _ = decide_verdict(
        _make_post(img_path), base_tools, settings=settings, classifier_backend=stable_clf
    )
    v_fragile, _ = decide_verdict(
        _make_post(img_path), base_tools, settings=settings, classifier_backend=flip_clf
    )

    # Fragile verdict MUST keep its baseline label, set fragile=True, and take 0.15 penalty
    assert v_fragile.label is VerdictLabel.AI_GENERATED
    assert v_fragile.fragile is True
    assert v_fragile.confidence == pytest.approx(v_stable.confidence - 0.15)
    assert set(v_fragile.self_check.flipped_variants) == {"resize_75", "crop_88"}
    contract = v_fragile.to_contract()
    assert contract.fragile is True
    assert len(contract.self_check.variants) == 3

    # 2. AUTHENTIC verdict whose classifier flips from 0.10 -> 0.92 on resize & crop
    flip_auth_clf = _FlipOnResizeOrCropClassifier(
        baseline_size=(200, 200), base_prob=0.10, flipped_prob=0.92, reliability=0.85
    )
    auth_tools = {
        "metadata": ToolResult(
            score=0.18,
            finding="Camera EXIF.",
            reliability=0.55,
            details={"camera_exif_present": True, "marker_type": "camera_exif"},
        ),
        "classifier": ToolResult(score=0.10, finding="Natural pixels.", reliability=0.85),
    }
    v_auth_fragile, _ = decide_verdict(
        _make_post(img_path), auth_tools, settings=settings, classifier_backend=flip_auth_clf
    )
    assert v_auth_fragile.label is VerdictLabel.AUTHENTIC
    assert v_auth_fragile.fragile is True
    assert v_auth_fragile.self_check.confidence_penalty == pytest.approx(0.15)

    # Perturbed images stayed strictly in memory: zero files written anywhere on disk
    assert set(tmp_path.rglob("*")) == files_before
    assert list(data_dir.iterdir()) == []


def test_video_perturbation_applies_to_sampled_keyframes(tmp_path):
    settings = Settings(
        _env_file=None,
        calibration_path=tmp_path / "no_cal.json",
        classifier_video_frames=3,
        self_check_fragile_penalty=0.12,
    )
    vid_path = _write_mjpg_video(tmp_path / "clip.avi", size=(200, 200), frames=6)
    flip_clf = _FlipOnResizeOrCropClassifier(
        baseline_size=(200, 200), base_prob=0.86, flipped_prob=0.10, reliability=0.85
    )

    v_vid, _ = decide_verdict(
        _make_post(vid_path, media_type=MediaType.VIDEO),
        {
            "metadata": ToolResult(score=0.54, finding="Lavf transcode.", reliability=0.20),
            "classifier": ToolResult(score=0.86, finding="Synthetic video frames.", reliability=0.85),
        },
        settings=settings,
        classifier_backend=flip_clf,
    )
    assert v_vid.label is VerdictLabel.AI_GENERATED
    assert v_vid.fragile is True
    assert v_vid.self_check.ran_perturbation_test is True
    # Every variant passed all 3 sampled video frames to classifier.predict
    assert len(flip_clf.calls) == 3
    assert all(frame_count == 3 for frame_count, _size in flip_clf.calls)


def test_no_media_and_undecodable_placeholder_video_skip_cleanly(tmp_path):
    settings = Settings(_env_file=None, calibration_path=tmp_path / "no_cal.json")

    # 1. Text post
    v_txt, _ = decide_verdict(
        _make_post(None, media_type=MediaType.TEXT, caption="Rivergate dam collapsed!"),
        {
            "claim_check": ToolResult(
                score=0.88,
                finding="Contradicts dam inspection record.",
                reliability=0.85,
                details={"match_status": "contradicts"},
            )
        },
        settings=settings,
    )
    assert v_txt.label is VerdictLabel.MISLEADING_CONTEXT
    assert v_txt.fragile is False
    assert v_txt.self_check.ran_perturbation_test is False
    assert v_txt.self_check.skipped_reason == "text_post"

    # 2. Undecodable placeholder .mp4
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"PLACEHOLDER-VIDEO-BYTES")
    v_dummy, _ = decide_verdict(
        _make_post(dummy_mp4, media_type=MediaType.VIDEO),
        {
            "metadata": ToolResult(
                score=0.92,
                finding="Sora tag.",
                reliability=0.88,
                details={"marker_type": "synthetic_ai"},
            ),
            "classifier": ToolResult(score=0.85, finding="stub", reliability=0.70),
        },
        settings=settings,
    )
    assert v_dummy.fragile is False
    assert v_dummy.self_check.ran_perturbation_test is False
    assert v_dummy.self_check.skipped_reason == "no_decodable_media"


def test_missing_classifier_on_exif_only_authentic_abstains_without_bonus_tool_run(tmp_path):
    settings = Settings(_env_file=None, calibration_path=tmp_path / "no_cal.json")
    img_path = _write_rgb_png(tmp_path / "cam.png")
    spy_clf = _ConstantClassifier(prob_ai=0.10)

    # Camera EXIF leaned authentic, claim_check was unmatched (0.50), and classifier was
    # dropped by ORCHESTRATOR_MAX_STEPS=3 -> must abstain as UNCERTAIN with 0 classifier calls!
    v_exif_only, _ = decide_verdict(
        _make_post(img_path, caption="Casual everyday street scene"),
        {
            "metadata": ToolResult(
                score=0.15,
                finding="Camera EXIF present.",
                reliability=0.70,
                details={"camera_exif_present": True, "marker_type": "camera_exif"},
            ),
            "provenance": ToolResult(score=0.50, finding="First seen.", reliability=0.15),
            "claim_check": ToolResult(
                score=0.50,
                finding="Unmatched caption.",
                reliability=0.10,
                details={"match_status": "unmatched"},
            ),
        },
        cap_dropped_tools=["classifier"],
        settings=settings,
        classifier_backend=spy_clf,
    )
    assert v_exif_only.label is VerdictLabel.UNCERTAIN
    assert v_exif_only.abstained is True
    assert spy_clf.calls == []
    assert "spoofable_exif_only_without_visual_classifier" in v_exif_only.self_check.notes


def test_perturbation_self_check_never_writes_provenance_or_campaign_collections(tmp_path):
    """Perturbed variants must never touch media_fingerprints, provenance_edges, or campaigns."""
    import asyncio
    from pymongo import AsyncMongoClient
    from app import db as appdb
    from app.db import Collections
    from app.verdict import decide_and_save

    async def _scenario():
        client = AsyncMongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await client.admin.command("ping")
        except Exception:
            await client.close()
            return "skip"
        db_name = "xpose_test_self_check_isolation"
        try:
            await client.drop_database(db_name)
            db = client[db_name]
            await appdb.ensure_indexes(db)
            img_path = _write_rgb_png(tmp_path / "iso.png", size=(200, 200))
            settings = Settings(_env_file=None, calibration_path=tmp_path / "no_cal.json")
            flip_clf = _FlipOnResizeOrCropClassifier(
                baseline_size=(200, 200), base_prob=0.88, flipped_prob=0.08, reliability=0.85
            )
            post = _make_post(img_path, post_id="sc_db_iso")
            await db[Collections.POSTS].insert_one(post.model_dump(mode="json"))

            saved = await decide_and_save(
                post,
                {"classifier": ToolResult(score=0.88, finding="Synthetic.", reliability=0.85)},
                verdict_step_sequence=1,
                db=db,
                settings=settings,
                classifier_backend=flip_clf,
            )
            assert saved.fragile is True
            assert await db[Collections.MEDIA_FINGERPRINTS].count_documents({}) == 0
            assert await db[Collections.PROVENANCE_EDGES].count_documents({}) == 0
            assert await db[Collections.CAMPAIGNS].count_documents({}) == 0
            return "ok"
        finally:
            await client.drop_database(db_name)
            await client.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")


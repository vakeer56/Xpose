from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import ExifTags, Image, PngImagePlugin

from app.models import MediaType, PipelineStatus, PlatformType, Post
from app.triage import (
    TriageConfig,
    compute_safeguard_floor,
    evaluate_triage,
    score_caption_urgency,
    score_dimension_anomaly,
    score_media_risk,
    score_source_risk,
    score_virality,
)

BASE_TIME = datetime(2026, 12, 11, 8, 0, 0, tzinfo=timezone.utc)


def make_post(**kw) -> Post:
    defaults = dict(
        platform_type=PlatformType.SOCIAL,
        author_handle="@organic_reader",
        author_followers=1_200,
        account_age_days=400,
        caption="Morning walk by the river",
        media_path=None,
        media_type=MediaType.TEXT,
        engagement_count=12,
        ingested_at=BASE_TIME,
    )
    defaults.update(kw)
    return Post(**defaults)


def save_camera_jpeg(path: Path, size: tuple[int, int] = (1600, 1200)) -> Path:
    img = Image.new("RGB", size, (60, 120, 180))
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Canon"
    exif[ExifTags.Base.Model] = "EOS R6"
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def save_stripped_png(path: Path, size: tuple[int, int] = (1280, 960)) -> Path:
    img = Image.new("RGB", size, (100, 140, 90))
    img.save(path, format="PNG")
    return path


def save_ai_tagged_png(path: Path, size: tuple[int, int] = (1024, 1024)) -> Path:
    img = Image.new("RGB", size, (200, 50, 120))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "ultra realistic portrait, Steps: 30, Sampler: Euler, ComfyUI")
    img.save(path, format="PNG", pnginfo=meta)
    return path


# ---------------------------------------------------------------- virality
def test_virality_scales_with_reach_and_velocity():
    cfg = TriageConfig()
    quiet = score_virality(make_post(author_followers=1_000, engagement_count=5), cfg)
    viral_big = score_virality(make_post(author_followers=10_000, engagement_count=2_500), cfg)
    viral_tiny = score_virality(make_post(author_followers=20, engagement_count=300), cfg)

    assert quiet.score < 0.20
    assert viral_big.score > 0.60
    assert viral_tiny.velocity_score == 1.0
    assert viral_tiny.score > 0.85


def test_virality_denominator_floor_prevents_zero_follower_noise():
    cfg = TriageConfig()
    noise = score_virality(make_post(author_followers=0, engagement_count=3), cfg)
    assert noise.velocity_score < 0.15
    assert noise.score < 0.20


# ---------------------------------------------------------------- source risk
def test_source_risk_age_and_followers():
    cfg = TriageConfig()
    veteran = score_source_risk(make_post(account_age_days=500, author_followers=2_000), [], cfg)
    fresh = score_source_risk(make_post(account_age_days=1, author_followers=5), [], cfg)

    assert veteran.score == 0.0
    assert fresh.age_risk > 0.95
    assert fresh.follower_risk > 0.70
    assert fresh.score >= 0.60


def test_source_risk_bot_timing_same_author_and_window_boundary():
    cfg = TriageConfig(burst_window_s=30.0)
    target = make_post(post_id="p0", author_handle="@bot1", ingested_at=BASE_TIME)
    inside_1 = make_post(
        post_id="p1", author_handle="@bot1", ingested_at=BASE_TIME - timedelta(seconds=10)
    )
    inside_2 = make_post(
        post_id="p2", author_handle="@bot1", ingested_at=BASE_TIME - timedelta(seconds=20)
    )
    outside = make_post(
        post_id="p3", author_handle="@bot1", ingested_at=BASE_TIME - timedelta(seconds=45)
    )

    only_outside = score_source_risk(target, [outside], cfg)
    assert only_outside.timing_risk == 0.0

    in_burst = score_source_risk(target, [inside_1, inside_2, outside], cfg)
    assert in_burst.same_author_recent == 2
    assert in_burst.timing_risk == 1.0
    assert in_burst.score >= 0.85


def test_source_risk_coordinated_cross_account_burst(tmp_path):
    cfg = TriageConfig(burst_window_s=30.0, burst_gap_s=2.5)
    img_a = save_stripped_png(tmp_path / "a.png")
    img_b = save_stripped_png(tmp_path / "b.png")  # identical bytes

    p1 = make_post(
        post_id="c1",
        author_handle="@fresh_1",
        account_age_days=2,
        author_followers=12,
        caption="Short",
        media_type=MediaType.IMAGE,
        media_path=str(img_a),
        ingested_at=BASE_TIME,
    )
    p2 = make_post(
        post_id="c2",
        author_handle="@fresh_2",
        account_age_days=3,
        author_followers=8,
        caption="Different short text",
        media_type=MediaType.IMAGE,
        media_path=str(img_b),
        ingested_at=BASE_TIME + timedelta(seconds=1),
    )
    res = score_source_risk(p1, [p1, p2], cfg)
    assert res.content_echo_recent == 1
    assert res.young_burst_recent == 1
    assert res.timing_risk >= 0.70
    assert res.score >= 0.80


# ---------------------------------------------------------------- media risk & hard caps
def test_media_risk_camera_exif_vs_stripped_vs_ai_tagged(tmp_path):
    cfg = TriageConfig()
    cam = save_camera_jpeg(tmp_path / "cam.jpg")
    stripped = save_stripped_png(tmp_path / "stripped.png")
    ai_img = save_ai_tagged_png(tmp_path / "ai.png")

    r_cam = score_media_risk(
        make_post(media_type=MediaType.IMAGE, media_path=str(cam)), cfg
    )
    r_strip = score_media_risk(
        make_post(media_type=MediaType.IMAGE, media_path=str(stripped)), cfg
    )
    r_ai = score_media_risk(
        make_post(media_type=MediaType.IMAGE, media_path=str(ai_img)), cfg
    )

    assert r_cam.has_camera_exif is True and r_cam.has_ai_marker is False
    assert r_cam.score == pytest.approx(0.15)

    assert r_strip.has_camera_exif is False and r_strip.has_ai_marker is False
    assert 0.55 <= r_strip.score <= 0.70

    assert r_ai.has_ai_marker is True
    assert r_ai.score >= 0.88


def test_dimension_and_caption_urgency_signals_are_strictly_capped(tmp_path):
    # 1024x1024 triggers BOTH diffusion-resolution (+0.12) and square (+0.04) = 0.16 raw,
    # which must be clamped to dimension_cap (default 0.08, or custom cap).
    assert score_dimension_anomaly((1024, 1024), cap=0.08) == 0.08
    assert score_dimension_anomaly((1024, 1024), cap=0.03) == 0.03
    assert score_dimension_anomaly((1600, 1200), cap=0.08) == 0.0

    screaming = (
        "BREAKING!! LEAKED!! EXPOSED!! SHARE BEFORE IT IS DELETED!! "
        "SHOCKING URGENT CAUGHT ON CAMERA!!"
    )
    assert score_caption_urgency(screaming, cap=0.10) == 0.10
    assert score_caption_urgency(screaming, cap=0.04) == 0.04
    assert score_caption_urgency("Quiet afternoon in the park", cap=0.10) == 0.0

    # Even with a screaming caption AND 1024x1024 square crop, an authentic camera-EXIF photo
    # from an established account stays TRIAGED_SAFE because both auxiliary signals are capped.
    cam_sq = save_camera_jpeg(tmp_path / "cam_sq.jpg", size=(1024, 1024))
    decision = evaluate_triage(
        make_post(
            media_type=MediaType.IMAGE,
            media_path=str(cam_sq),
            caption=screaming,
            engagement_count=10,
        ),
        [],
        TriageConfig(),
    )
    assert decision.breakdown.media.dimension_bonus == 0.08
    assert decision.breakdown.media.caption_urgency_bonus == 0.10
    assert decision.status is PipelineStatus.TRIAGED_SAFE


def test_media_risk_video_headers_and_missing_files(tmp_path):
    cfg = TriageConfig()
    valid_mp4 = tmp_path / "valid.mp4"
    valid_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64)
    ai_mp4 = tmp_path / "ai.mp4"
    ai_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"encoder=Sora Runway" + b"\x00" * 64)

    r_valid = score_media_risk(make_post(media_type=MediaType.VIDEO, media_path=str(valid_mp4)), cfg)
    r_ai = score_media_risk(make_post(media_type=MediaType.VIDEO, media_path=str(ai_mp4)), cfg)
    r_missing = score_media_risk(
        make_post(media_type=MediaType.IMAGE, media_path=str(tmp_path / "missing.png")), cfg
    )

    assert r_valid.file_missing_or_corrupt is False and r_valid.score == pytest.approx(0.55)
    assert r_ai.has_ai_marker is True and r_ai.score >= 0.85
    assert r_missing.file_missing_or_corrupt is True and r_missing.score >= 0.75


# ---------------------------------------------------------------- explicit safeguard formula
def test_explicit_safeguard_formula_values():
    # Below or equal to knee (0.50) -> 0.0
    assert compute_safeguard_floor(0.20, 0.50, 0.10, knee=0.50, slope=1.30) == 0.0
    assert compute_safeguard_floor(0.0, 0.0, 0.0, knee=0.50, slope=1.30) == 0.0

    # Above knee: clamp01(1.30 * (s_max - 0.50))
    assert compute_safeguard_floor(0.80, 0.10, 0.0, knee=0.50, slope=1.30) == pytest.approx(0.39)
    assert compute_safeguard_floor(0.10, 0.90, 0.0, knee=0.50, slope=1.30) == pytest.approx(0.52)
    assert compute_safeguard_floor(0.10, 0.20, 1.00, knee=0.50, slope=1.30) == pytest.approx(0.65)
    # Clamped at 1.0 for steep slopes
    assert compute_safeguard_floor(1.00, 0.0, 0.0, knee=0.30, slope=2.00) == 1.0


def test_safeguard_rescues_single_extreme_signal_in_evaluate_triage():
    # Plain text post (media=0.05) with zero engagement (virality=0.0) in a bot spam burst:
    # weighted_score = 0.35 * 0.85 + 0.40 * 0.05 + 0.25 * 0.0 = 0.3175 < 0.38,
    # safeguard_floor = 1.30 * (0.85 - 0.50) = 0.455 >= 0.38 -> INVESTIGATING!
    target = make_post(post_id="b0", author_handle="@spam", engagement_count=0)
    peers = [
        make_post(post_id="b1", author_handle="@spam", ingested_at=BASE_TIME - timedelta(seconds=3)),
        make_post(post_id="b2", author_handle="@spam", ingested_at=BASE_TIME - timedelta(seconds=6)),
    ]

    with_safeguard = evaluate_triage(target, peers, TriageConfig())
    assert with_safeguard.weighted_score < 0.38
    assert with_safeguard.safeguard_floor == pytest.approx(0.455)
    assert with_safeguard.score == with_safeguard.safeguard_floor
    assert with_safeguard.status is PipelineStatus.INVESTIGATING

    without_safeguard = evaluate_triage(target, peers, TriageConfig(safeguard_slope=0.0))
    assert without_safeguard.safeguard_floor == 0.0
    assert without_safeguard.score == without_safeguard.weighted_score
    assert without_safeguard.status is PipelineStatus.TRIAGED_SAFE


# ---------------------------------------------------------------- end-to-end status classification
def test_calm_authentic_posts_marked_safe_and_risky_marked_investigating(tmp_path):
    cfg = TriageConfig()
    cam = save_camera_jpeg(tmp_path / "photo.jpg")
    ai_img = save_ai_tagged_png(tmp_path / "synth.png")

    calm_text = evaluate_triage(make_post(), [], cfg)
    calm_photo = evaluate_triage(
        make_post(media_type=MediaType.IMAGE, media_path=str(cam)), [], cfg
    )
    ai_post = evaluate_triage(
        make_post(media_type=MediaType.IMAGE, media_path=str(ai_img), engagement_count=0), [], cfg
    )

    assert calm_text.status is PipelineStatus.TRIAGED_SAFE
    assert calm_photo.status is PipelineStatus.TRIAGED_SAFE
    assert ai_post.status is PipelineStatus.INVESTIGATING

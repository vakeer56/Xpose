from __future__ import annotations

import asyncio
import socket
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.models import MediaType, PlatformType, Post
from app.tools import classifier
from app.tools.classifier import ClassifierPrediction


def run(coro):
    return asyncio.run(coro)


def make_post(path: Path | None, media_type: MediaType = MediaType.IMAGE) -> Post:
    return Post(
        platform_type=PlatformType.SOCIAL,
        author_handle="@viewer",
        author_followers=250,
        account_age_days=200,
        caption="Check this visual",
        media_path=str(path) if path else None,
        media_type=media_type,
    )


def write_authentic_noisy_photo(path: Path, size: int = 256) -> Path:
    """Natural-texture synthetic camera fixture with realistic sensor grain."""
    rng = np.random.default_rng(12345)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base_r = 90.0 + 40.0 * np.sin(xx / 13.0) + 25.0 * np.cos(yy / 9.0)
    base_g = 110.0 + 35.0 * np.cos((xx + yy) / 11.0)
    base_b = 130.0 + 30.0 * np.sin(yy / 7.0)
    img = np.stack([base_r, base_g, base_b], axis=-1)
    grain = rng.normal(0.0, 14.0, size=img.shape)
    noisy = np.clip(img + grain, 0, 255).astype(np.uint8)
    Image.fromarray(noisy, mode="RGB").save(path, format="PNG")
    return path


def write_planted_smooth_ai_image(path: Path, size: int = 256) -> Path:
    """Oversmoothed airbrushed synthetic gradient + 2x2 upsampling block structure."""
    half = size // 2
    yy, xx = np.mgrid[0:half, 0:half].astype(np.float32)
    r = 40.0 + 160.0 * (xx / half)
    g = 60.0 + 120.0 * (yy / half)
    b = 180.0 - 100.0 * (xx / half)
    coarse = np.stack([r, g, b], axis=-1)
    # 2x2 nearest upsampling produces smooth interiors + stride-2 boundary steps
    upsampled = coarse.repeat(2, axis=0).repeat(2, axis=1)
    arr = np.clip(upsampled, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_mock_classifier_distinguishes_authentic_and_planted_fake_offline(tmp_path, monkeypatch):
    def forbid_network(*_a, **_kw):
        raise AssertionError("Classifier mock mode must never touch the network")

    monkeypatch.setattr(socket, "create_connection", forbid_network)

    auth_path = write_authentic_noisy_photo(tmp_path / "authentic_scene.png")
    fake_path = write_planted_smooth_ai_image(tmp_path / "planted_synthetic.png")
    settings = Settings(_env_file=None, classifier_provider="mock")

    res_auth = run(classifier.run(make_post(auth_path), settings=settings))
    res_auth_repeat = run(classifier.run(make_post(auth_path), settings=settings))
    res_fake = run(classifier.run(make_post(fake_path), settings=settings))

    # Deterministic and clearly separated
    assert res_auth.score == res_auth_repeat.score
    assert res_auth.score < 0.25
    assert res_fake.score > 0.75
    assert res_auth.reliability == pytest.approx(0.65)
    assert res_fake.reliability == pytest.approx(0.65)


def test_classifier_supports_swappable_custom_backend(tmp_path):
    class StubPretrainedBackend:
        name = "custom_stub"

        def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction:
            return ClassifierPrediction(
                prob_ai=0.91,
                reliability=0.88,
                model_name="stub-vit-deepfake",
                signals={"mock": False, "frame_count": len(frames)},
            )

    img_path = write_authentic_noisy_photo(tmp_path / "sample.png", size=128)
    res = run(classifier.run(make_post(img_path), backend=StubPretrainedBackend()))
    assert res.score == pytest.approx(0.91)
    assert res.reliability == pytest.approx(0.88)
    assert res.details["provider"] == "custom_stub"
    assert res.details["model_name"] == "stub-vit-deepfake"


def test_classifier_decodes_real_video_and_falls_back_on_placeholder_video(tmp_path):
    # Write a real decodable AVI/MJPG video via OpenCV
    real_vid = tmp_path / "planted_ai_clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(real_vid), fourcc, 5.0, (160, 160))
    assert writer.isOpened()
    smooth_frame = np.full((160, 160, 3), (40, 120, 200), dtype=np.uint8)
    for _ in range(6):
        writer.write(smooth_frame)
    writer.release()

    res_real = run(classifier.run(make_post(real_vid, media_type=MediaType.VIDEO)))
    assert res_real.score > 0.75
    assert res_real.reliability > 0.0
    assert res_real.details["frame_count"] == 3

    # Undecodable placeholder .mp4 falls back cleanly without raising
    placeholder_vid = tmp_path / "placeholder.mp4"
    placeholder_vid.write_bytes(b"PLACEHOLDER-VIDEO-BYTES-ONLY")
    res_dummy = run(classifier.run(make_post(placeholder_vid, media_type=MediaType.VIDEO)))
    assert res_dummy.score == 0.50
    assert res_dummy.reliability == 0.0
    assert res_dummy.details["decodable_frames"] == 0


def test_huggingface_backend_label_mapping_and_offline_predict(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("torch")

    # Simulate dima806/ai_vs_real_image_detection's id2label={0: 'REAL', 1: 'FAKE'} offline
    backend = classifier.HuggingFaceClassifierBackend.__new__(classifier.HuggingFaceClassifierBackend)
    backend.model_name = "dima806/ai_vs_real_image_detection"
    backend._pipe = lambda _img: [
        {"label": "FAKE", "score": 0.91},
        {"label": "REAL", "score": 0.09},
    ]

    img_path = write_authentic_noisy_photo(tmp_path / "hf_sample.png", size=64)
    res = run(classifier.run(make_post(img_path), backend=backend))

    assert res.score == pytest.approx(0.91)
    assert res.reliability == pytest.approx(0.78)
    assert res.details["provider"] == "huggingface"
    assert res.details["mock"] is False
    assert res.details["model_name"] == "dima806/ai_vs_real_image_detection"

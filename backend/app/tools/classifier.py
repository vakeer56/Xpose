"""AI-generated media classifier behind a swappable ``ClassifierBackend`` interface.

* ``CLASSIFIER_PROVIDER=mock`` (default): deterministic, offline heuristic stub using
  pixel residual statistics. Requires zero model downloads and zero network access.
  NOTE: the mock backend only keeps the pipeline runnable offline for development/tests
  and is NOT a real deepfake detector.
* ``CLASSIFIER_PROVIDER=huggingface``: lazy-loads a pretrained Hugging Face vision
  classification pipeline when configured.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from pymongo.asynchronous.database import AsyncDatabase

from app.config import Settings, get_settings
from app.models import MediaType, Post, ToolResult
from app.tools._media import extract_video_frames, load_rgb_image


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class ClassifierPrediction(BaseModel):
    prob_ai: float = Field(ge=0.0, le=1.0)
    reliability: float = Field(ge=0.0, le=1.0)
    model_name: str
    signals: dict[str, Any] = Field(default_factory=dict)


class ClassifierBackend(Protocol):
    name: str

    def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction: ...


class MockClassifierBackend:
    """Deterministic offline heuristic backend (no model weights, no network).

    Inspects high-frequency 2D Laplacian sensor-noise residuals and 2x2 upsampling
    periodicity strictly from pixel values (never file paths or labels):
    * Natural camera photos exhibit ubiquitous sensor shot/read noise across local
      neighborhoods -> low ``prob_ai``.
    * Smooth synthetic renders or checkerboard-upsampled synthetic fixtures exhibit
      near-zero local noise residuals or strong stride-2 periodicity -> high ``prob_ai``.
    """

    name = "mock"

    def __init__(self, model_name: str = "mock-pixel-v1") -> None:
        self.model_name = model_name

    def _score_single(self, img: Image.Image) -> tuple[float, float, dict[str, float]]:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        min_dim = min(h, w)

        if min_dim < 4:
            return 0.50, 0.10, {"min_dim": float(min_dim)}

        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        # 2D discrete Laplacian high-frequency residual
        center = gray[1:-1, 1:-1]
        lap = (
            4.0 * center
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        )
        abs_lap = np.abs(lap)
        median_hf = float(np.median(abs_lap))
        smooth_frac = float(np.mean(abs_lap < 1.5))

        # Stride-2 checkerboard periodicity cue (common in synthetic upsamplers)
        row_diff = np.diff(gray, axis=1)
        if row_diff.shape[1] >= 4:
            even_mag = float(np.mean(np.abs(row_diff[:, 0::2])))
            odd_mag = float(np.mean(np.abs(row_diff[:, 1::2])))
            imbalance = abs(even_mag - odd_mag) / (even_mag + odd_mag + 1.0)
        else:
            imbalance = 0.0

        # Map high-frequency camera grain to authenticity and oversmoothing/periodicity to synthetic
        noise_authentic = _clamp01(median_hf / 12.0)
        smooth_synthetic = _clamp01(0.65 * (1.0 - noise_authentic) + 0.35 * smooth_frac)
        checker_bonus = _clamp01(imbalance * 1.4)
        prob_ai = _clamp01(0.85 * smooth_synthetic + 0.35 * checker_bonus)

        # Tiny images (<64px, e.g. 8x8 test placeholders) carry low forensic resolution
        if min_dim < 32:
            rel = 0.20
        elif min_dim < 128:
            rel = 0.45
        else:
            rel = 0.65

        return (
            round(prob_ai, 4),
            rel,
            {
                "median_hf_residual": round(median_hf, 4),
                "smooth_patch_fraction": round(smooth_frac, 4),
                "stride2_imbalance": round(imbalance, 4),
                "min_dim": float(min_dim),
            },
        )

    def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction:
        if not frames:
            return ClassifierPrediction(
                prob_ai=0.50,
                reliability=0.0,
                model_name=self.model_name,
                signals={"frame_count": 0},
            )
        per_frame = [self._score_single(f) for f in frames]
        probs = [p for p, _, _ in per_frame]
        rels = [r for _, r, _ in per_frame]
        # Aggregate video keyframes with 60% max + 40% mean so a localized synthetic segment registers
        agg_prob = probs[0] if len(probs) == 1 else (0.60 * max(probs) + 0.40 * (sum(probs) / len(probs)))
        return ClassifierPrediction(
            prob_ai=round(_clamp01(agg_prob), 4),
            reliability=round(sum(rels) / len(rels), 4),
            model_name=self.model_name,
            signals={
                "mock": True,
                "frame_count": len(frames),
                "frame_probs": probs,
                "primary_frame": per_frame[0][2],
            },
        )


class HuggingFaceClassifierBackend:
    """Lazy-loaded Hugging Face image-classification adapter (never imported in mock mode)."""

    name = "huggingface"

    _SYNTH_LABELS = ("artificial", "ai", "fake", "deepfake", "synthetic", "generated", "sd", "gan")
    _REAL_LABELS = ("real", "authentic", "human", "natural", "realism")

    def __init__(self, model_name: str) -> None:
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional heavy dependency
            raise RuntimeError(
                "transformers is required for CLASSIFIER_PROVIDER=huggingface"
            ) from exc
        self.model_name = model_name
        self._pipe = pipeline("image-classification", model=model_name)

    def _prob_for_image(self, img: Image.Image) -> float:
        preds = self._pipe(img)
        synth_score = 0.0
        real_score = 0.0
        for item in preds:
            lbl = str(item.get("label", "")).lower()
            sc = float(item.get("score", 0.0))
            if any(tok in lbl for tok in self._SYNTH_LABELS):
                synth_score += sc
            elif any(tok in lbl for tok in self._REAL_LABELS):
                real_score += sc
        if synth_score + real_score > 0:
            return _clamp01(synth_score / (synth_score + real_score))
        return 0.50

    def predict(self, frames: Sequence[Image.Image]) -> ClassifierPrediction:
        if not frames:
            return ClassifierPrediction(
                prob_ai=0.50, reliability=0.0, model_name=self.model_name, signals={"frame_count": 0}
            )
        probs = [round(self._prob_for_image(f), 4) for f in frames]
        agg = probs[0] if len(probs) == 1 else (0.60 * max(probs) + 0.40 * (sum(probs) / len(probs)))
        return ClassifierPrediction(
            prob_ai=round(_clamp01(agg), 4),
            reliability=0.78,
            model_name=self.model_name,
            signals={"mock": False, "frame_count": len(frames), "frame_probs": probs},
        )


_cached_hf: dict[str, HuggingFaceClassifierBackend] = {}


def get_classifier(settings: Settings | None = None) -> ClassifierBackend:
    s = settings or get_settings()
    if s.classifier_provider == "mock":
        return MockClassifierBackend(model_name=s.classifier_model)
    if s.classifier_provider == "huggingface":
        if s.classifier_model not in _cached_hf:
            _cached_hf[s.classifier_model] = HuggingFaceClassifierBackend(s.classifier_model)
        return _cached_hf[s.classifier_model]
    raise ValueError(f"Unknown CLASSIFIER_PROVIDER: {s.classifier_provider}")


async def run(
    post: Post,
    *,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    backend: ClassifierBackend | None = None,
) -> ToolResult:
    """Run the configured AI-media classifier on an image or sampled video keyframes."""
    del db
    s = settings or get_settings()

    if post.media_type is MediaType.TEXT:
        return ToolResult(
            score=0.50,
            finding="Text-only post; visual AI classifier is not applicable.",
            reliability=0.0,
            details={"applicable": False, "media_type": "text"},
        )

    if not post.media_path:
        return ToolResult(
            score=0.50,
            finding="No media file attached; visual AI classifier abstained.",
            reliability=0.0,
            details={"applicable": True, "error": "missing_media_path"},
        )

    path = Path(post.media_path)
    frames: list[Image.Image] = []
    if post.media_type is MediaType.IMAGE:
        img = load_rgb_image(path)
        if img is not None:
            frames = [img]
    else:
        frames = extract_video_frames(path, max_frames=s.classifier_video_frames)

    if not frames:
        kind = "Image" if post.media_type is MediaType.IMAGE else "Video"
        return ToolResult(
            score=0.50,
            finding=f"{kind} could not be decoded into visual frames; classifier abstained.",
            reliability=0.0,
            details={"applicable": True, "decodable_frames": 0},
        )

    clf = backend if backend is not None else get_classifier(s)
    pred = clf.predict(frames)

    if pred.prob_ai >= 0.70:
        verdict_phrase = "exhibits strong synthetic/AI-generation visual patterns"
    elif pred.prob_ai <= 0.30:
        verdict_phrase = "matches natural camera noise and texture statistics"
    else:
        verdict_phrase = "shows mixed/inconclusive visual statistics"

    mode_tag = " (mock heuristic backend)" if pred.signals.get("mock") else ""
    finding = (
        f"Visual classifier ({pred.model_name}{mode_tag}) {verdict_phrase} "
        f"(AI probability={pred.prob_ai:.2f})."
    )
    return ToolResult(
        score=pred.prob_ai,
        finding=finding,
        reliability=pred.reliability,
        details={
            "applicable": True,
            "provider": clf.name,
            "model_name": pred.model_name,
            **pred.signals,
        },
    )

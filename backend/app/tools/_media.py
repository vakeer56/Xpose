"""Shared image/video loading utilities for forensic tools."""

from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image, ImageOps, UnidentifiedImageError


def load_rgb_image(path: Path) -> Image.Image | None:
    """Load an image respecting EXIF orientation and convert to RGB, or None if unreadable."""
    try:
        with Image.open(path) as im:
            transposed = ImageOps.exif_transpose(im)
            return transposed.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def extract_video_frames(path: Path, max_frames: int = 3) -> list[Image.Image]:
    """Sample up to ``max_frames`` evenly spaced RGB frames from a video via OpenCV.

    Returns an empty list cleanly when a file is missing or not a decodable container
    (such as dummy placeholder .mp4 test files).
    """
    if max_frames <= 0 or not path.is_file():
        return []

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return []

    frames: list[Image.Image] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 1:
            count = min(max_frames, total)
            indices = sorted({int(round(i * (total - 1) / max(count - 1, 1))) for i in range(count)})
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None and bgr.size > 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
        if not frames:
            # Fallback for streams that don't report frame count accurately
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while len(frames) < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None or bgr.size == 0:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
    finally:
        cap.release()
    return frames

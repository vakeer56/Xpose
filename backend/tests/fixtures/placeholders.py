"""Placeholder fixtures: solid-colour PNGs and dummy video bytes. No real people.

Build a demo dataset:  uv run python -m tests.fixtures.placeholders tests/fixtures/demo
"""

from __future__ import annotations

import csv
import struct
import sys
import zlib
from pathlib import Path

HEADER = ["file", "media_type", "platform_type", "caption", "is_fake", "fake_type",
          "campaign_id", "generator", "split"]


def write_png(path: Path, rgb: tuple[int, int, int], size: int = 8) -> Path:
    """Minimal valid PNG of a single colour (stdlib only)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def write_fake_video(path: Path, seed: int) -> Path:
    """Placeholder bytes with a video extension (not decodable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"PLACEHOLDER-VIDEO-" + str(seed).encode() * 16)
    return path


def build_demo(root: Path) -> Path:
    """Write placeholder media + manifest.csv under root; return manifest path."""
    root = Path(root)
    for i in range(6):
        write_png(root / f"authentic/img_{i}.png", (40 * i, 120, 200 - 30 * i))
    write_fake_video(root / "authentic/clip_0.mp4", 0)
    write_png(root / "fake/ai_generated/gen_0.png", (250, 10, 10))
    write_png(root / "fake/ai_generated/gen_1.png", (10, 250, 10))
    write_png(root / "fake/ai_generated/camp_a.png", (200, 0, 200))
    write_fake_video(root / "fake/manipulated/edit_0.mp4", 1)
    write_fake_video(root / "fake/manipulated/camp_b.mp4", 2)

    rows = [
        ["authentic/img_0.png", "image", "social", "Sunset at the lake today", "false", "", "", "", "dev"],
        ["authentic/img_1.png", "image", "messaging", "Forwarding the market photo", "false", "", "", "", "test"],
        ["authentic/img_2.png", "image", "social", "Our team after the match", "false", "", "", "", "dev"],
        ["authentic/img_3.png", "image", "social", "New cafe opened downtown", "false", "", "", "", "test"],
        ["authentic/img_4.png", "image", "messaging", "Rain again in the city", "false", "", "", "", "dev"],
        ["authentic/clip_0.mp4", "video", "video", "Street festival highlights", "false", "", "", "", "test"],
        ["", "text", "social", "Traffic is slow on the ring road this morning", "false", "", "", "", "dev"],
        ["fake/ai_generated/gen_0.png", "image", "social", "Rare photo of a glowing mountain", "true", "ai_generated", "", "placeholder-gen", "dev"],
        ["fake/ai_generated/gen_1.png", "image", "messaging", "Look what washed up on the beach", "true", "ai_generated", "", "placeholder-gen", "test"],
        ["fake/manipulated/edit_0.mp4", "video", "video", "Official caught on camera", "true", "manipulated", "", "placeholder-edit", "test"],
        ["authentic/img_5.png", "image", "social", "Flood today in the capital (actually an old photo)", "true", "misleading_context", "", "", "dev"],
        # Campaign A: single row -> copied N times across fitting platforms.
        ["fake/ai_generated/camp_a.png", "image", "social", "BREAKING: share before it is deleted", "true", "ai_generated", "camp-A", "placeholder-gen", "test"],
        # Campaign B: grouped rows sharing a campaign_id.
        ["fake/manipulated/camp_b.mp4", "video", "social", "Leaked clip, spread the word", "true", "manipulated", "camp-B", "placeholder-edit", "test"],
        ["fake/manipulated/camp_b.mp4", "video", "messaging", "Leaked clip, spread the word", "true", "manipulated", "camp-B", "placeholder-edit", "test"],
        ["fake/manipulated/camp_b.mp4", "video", "video", "Leaked clip, spread the word", "true", "manipulated", "camp-B", "placeholder-edit", "test"],
    ]
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    return manifest


if __name__ == "__main__":
    print(build_demo(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/demo")))

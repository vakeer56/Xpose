"""Manifest loading and validation.

``file`` paths are resolved relative to the manifest's directory (data/manifest.csv -> data/).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from app.models import MediaType, PlatformType, VerdictLabel

REQUIRED_COLUMNS = (
    "file", "media_type", "platform_type", "caption", "is_fake", "fake_type", "campaign_id",
)
OPTIONAL_COLUMNS = ("generator", "split")

FAKE_TYPE_TO_LABEL = {
    "ai_generated": VerdictLabel.AI_GENERATED,
    "manipulated": VerdictLabel.MANIPULATED,
    "misleading_context": VerdictLabel.MISLEADING_CONTEXT,
}
SPLITS = ("dev", "test")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# Platform types that can plausibly carry each media type.
PLATFORMS_FOR_MEDIA: dict[MediaType, tuple[PlatformType, ...]] = {
    MediaType.IMAGE: (PlatformType.SOCIAL, PlatformType.MESSAGING),
    MediaType.VIDEO: (PlatformType.SOCIAL, PlatformType.MESSAGING, PlatformType.VIDEO),
    MediaType.TEXT: (PlatformType.SOCIAL, PlatformType.MESSAGING),
}

_TRUE = {"true", "1", "yes", "y"}
_FALSE = {"false", "0", "no", "n"}


@dataclass(frozen=True)
class ManifestRow:
    line: int  # 1-based CSV line number (header = 1)
    file: str
    path: Path | None  # resolved absolute path; None for text posts
    media_type: MediaType
    platform_type: PlatformType
    caption: str
    is_fake: bool
    fake_type: str | None
    campaign_id: str | None
    generator: str | None
    split: str | None

    @property
    def label(self) -> VerdictLabel:
        return FAKE_TYPE_TO_LABEL[self.fake_type] if self.is_fake else VerdictLabel.AUTHENTIC


@dataclass
class ValidationReport:
    rows: list[ManifestRow] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class ManifestError(ValueError):
    pass


def _validate_row(raw: dict[str, str], line: int, base: Path, errs: list[str]) -> ManifestRow | None:
    def get(col: str) -> str:
        return (raw.get(col) or "").strip()

    n0 = len(errs)

    def err(msg: str) -> None:
        errs.append(f"line {line}: {msg}")

    try:
        media_type = MediaType(get("media_type").lower())
    except ValueError:
        err(f"media_type {get('media_type')!r} not in {[m.value for m in MediaType]}")
        media_type = None
    try:
        platform_type = PlatformType(get("platform_type").lower())
    except ValueError:
        err(f"platform_type {get('platform_type')!r} not in {[p.value for p in PlatformType]}")
        platform_type = None
    if media_type and platform_type and platform_type not in PLATFORMS_FOR_MEDIA[media_type]:
        err(f"platform_type {platform_type.value!r} does not fit media_type {media_type.value!r}")

    file_s, path = get("file"), None
    if media_type is MediaType.TEXT:
        if file_s:
            err("text posts must have an empty file")
    elif media_type is not None:
        if not file_s:
            err("file is required for image/video posts")
        else:
            path = (base / file_s).resolve()
            ext = path.suffix.lower()
            allowed = IMAGE_EXTS if media_type is MediaType.IMAGE else VIDEO_EXTS
            if ext not in allowed:
                err(f"extension {ext!r} does not match media_type {media_type.value!r}")
            if not path.is_file():
                err(f"file not found: {file_s}")
            elif path.stat().st_size == 0:
                err(f"file is empty: {file_s}")

    is_fake_s = get("is_fake").lower()
    is_fake = is_fake_s in _TRUE
    if is_fake_s not in _TRUE | _FALSE:
        err(f"is_fake {get('is_fake')!r} must be true/false")

    fake_type = get("fake_type").lower() or None
    if is_fake and fake_type is None:
        err("is_fake=true requires a fake_type")
    if not is_fake and fake_type is not None:
        err("authentic rows must have an empty fake_type")
    if fake_type is not None and fake_type not in FAKE_TYPE_TO_LABEL:
        err(f"fake_type {fake_type!r} not in {list(FAKE_TYPE_TO_LABEL)}")

    caption = get("caption")
    if fake_type == "misleading_context" and not caption:
        err("misleading_context requires a (false) caption")
    if media_type is MediaType.TEXT and not caption:
        err("text posts require a caption")

    campaign_id = get("campaign_id") or None
    if campaign_id and not is_fake:
        err("campaign_id is only allowed on fake rows")

    generator = get("generator") or None
    if generator and fake_type not in ("ai_generated", "manipulated"):
        err("generator is only allowed for ai_generated/manipulated rows")

    split = get("split").lower() or None
    if split is not None and split not in SPLITS:
        err(f"split {get('split')!r} not in {list(SPLITS)}")

    if len(errs) > n0:
        return None
    return ManifestRow(
        line=line, file=file_s, path=path, media_type=media_type, platform_type=platform_type,
        caption=caption, is_fake=is_fake, fake_type=fake_type, campaign_id=campaign_id,
        generator=generator, split=split,
    )


def validate_manifest(manifest_path: Path) -> ValidationReport:
    report = ValidationReport()
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        report.errors.append(f"manifest not found: {manifest_path}")
        return report
    base = manifest_path.parent.resolve()

    with manifest_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            report.errors.append(f"missing required columns: {missing}")
            return report
        unknown = [c for c in header if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
        if unknown:
            report.warnings.append(f"unknown columns ignored: {unknown}")

        for i, raw in enumerate(reader, start=2):
            if not any((v or "").strip() for v in raw.values()):
                continue  # blank line
            row = _validate_row(raw, i, base, report.errors)
            if row is not None:
                report.rows.append(row)

    if not report.rows and not report.errors:
        report.warnings.append("manifest has no data rows")

    # Campaign consistency.
    by_campaign: dict[str, list[ManifestRow]] = {}
    for r in report.rows:
        if r.campaign_id:
            by_campaign.setdefault(r.campaign_id, []).append(r)
    for cid, rows in by_campaign.items():
        if len({r.fake_type for r in rows}) > 1:
            report.warnings.append(f"campaign {cid!r} mixes fake_types")
    return report


def load_manifest(manifest_path: Path) -> list[ManifestRow]:
    report = validate_manifest(manifest_path)
    if not report.ok:
        raise ManifestError("invalid manifest:\n  " + "\n  ".join(report.errors))
    return report.rows

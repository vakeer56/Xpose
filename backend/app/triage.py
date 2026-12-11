"""Triage agent: configurable risk scoring that decides which posts to investigate.

Pure scoring module (no database calls). Combines three normalized pillars in [0, 1]:
1. Virality: log-scaled engagement reach + engagement-to-follower velocity ratio.
2. Source risk: young account age, low follower count, and bot-like timing in a
   sliding recent-posts window (same-author rapid fire, cross-account duplicate
   content echo, and tight inter-arrival bursts among young accounts).
3. Quick media-risk check: Pillow header/EXIF/text-chunk inspection on images,
   lightweight container/tag check on videos, plus strictly capped bonuses for
   diffusion-like dimensions and caption urgency.

Combination & explicit single-signal safeguard formula
------------------------------------------------------
Let S_source, S_media, S_virality in [0, 1] and weights w_s, w_m, w_v >= 0:

    W = w_s + w_m + w_v
    weighted_score = (w_s * S_source + w_m * S_media + w_v * S_virality) / W

    S_max = max(S_source, S_media, S_virality)
    safeguard_floor = clamp01(safeguard_slope * max(0.0, S_max - safeguard_knee))

    triage_score = clamp01(max(weighted_score, safeguard_floor))

Posts with ``triage_score >= threshold`` are marked ``INVESTIGATING``;
posts below ``threshold`` are marked ``TRIAGED_SAFE``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from PIL import ExifTags, Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.models import MediaType, PipelineStatus, Post

AI_GENERATOR_MARKERS = (
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "midjourney",
    "dall-e",
    "dalle",
    "flux",
    "firefly",
    "novelai",
    "invokeai",
    "imagen",
    "sora",
    "runway",
    "pika",
    "elevenlabs",
)

AI_INFO_KEYS = frozenset({"parameters", "prompt", "workflow", "dream", "sd-metadata"})

DIFFUSION_DIMENSIONS = frozenset({
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1024, 768),
    (768, 1024),
    (1344, 768),
    (768, 1344),
    (1216, 832),
    (832, 1216),
    (1152, 896),
    (896, 1152),
})

URGENCY_PATTERNS = (
    "breaking",
    "share before",
    "before it is deleted",
    "before it's deleted",
    "leaked",
    "exposed",
    "caught on camera",
    "spread the word",
    "shocking",
    "urgent",
    "must watch",
    "forwarded many times",
)

_WS_RE = re.compile(r"\s+")
_DATETIME_ORIGINAL_TAG = 36867  # EXIF DateTimeOriginal
_USER_COMMENT_TAG = 37510  # EXIF UserComment


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class TriageConfig(BaseModel):
    """All triage weights, caps, and thresholds in one configurable object."""

    threshold: float = Field(default=0.38, ge=0.0, le=1.0)
    weight_source: float = Field(default=0.35, ge=0.0)
    weight_media: float = Field(default=0.40, ge=0.0)
    weight_virality: float = Field(default=0.25, ge=0.0)

    # Explicit hinged single-signal safeguard parameters
    safeguard_knee: float = Field(default=0.50, ge=0.0, lt=1.0)
    safeguard_slope: float = Field(default=1.30, ge=0.0)

    # Sliding window parameters for bot-like timing
    burst_window_s: float = Field(default=30.0, ge=0.0)
    burst_gap_s: float = Field(default=2.5, ge=0.0)

    # Hard caps on weak auxiliary signals
    dimension_cap: float = Field(default=0.08, ge=0.0, le=0.25)
    caption_urgency_cap: float = Field(default=0.10, ge=0.0, le=0.25)

    # Normalization reference scales
    virality_high_engagement: int = Field(default=1_000, ge=1)
    virality_high_ratio: float = Field(default=2.0, gt=0.0)
    very_new_account_days: int = Field(default=7, ge=1)
    young_account_max_days: int = Field(default=90, ge=8)
    established_followers: int = Field(default=1_000, ge=1)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> TriageConfig:
        s = settings or get_settings()
        return cls(
            threshold=s.triage_threshold,
            weight_source=s.triage_weight_source,
            weight_media=s.triage_weight_media,
            weight_virality=s.triage_weight_virality,
            safeguard_knee=s.triage_safeguard_knee,
            safeguard_slope=s.triage_safeguard_slope,
            burst_window_s=s.triage_burst_window_s,
            burst_gap_s=s.triage_burst_gap_s,
            dimension_cap=s.triage_dimension_cap,
            caption_urgency_cap=s.triage_caption_urgency_cap,
        )


class ViralityBreakdown(BaseModel):
    reach_score: float
    velocity_score: float
    score: float


class SourceRiskBreakdown(BaseModel):
    age_risk: float
    follower_risk: float
    timing_risk: float
    same_author_recent: int = 0
    content_echo_recent: int = 0
    young_burst_recent: int = 0
    score: float


class MediaRiskBreakdown(BaseModel):
    base_risk: float
    metadata_signal: float
    dimension_bonus: float
    caption_urgency_bonus: float
    has_camera_exif: bool = False
    has_ai_marker: bool = False
    file_missing_or_corrupt: bool = False
    dimensions: tuple[int, int] | None = None
    score: float


class TriageBreakdown(BaseModel):
    virality: ViralityBreakdown
    source: SourceRiskBreakdown
    media: MediaRiskBreakdown


class TriageDecision(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    status: PipelineStatus
    threshold: float
    weighted_score: float
    safeguard_floor: float
    dominant_signal: Literal["source", "media", "virality"]
    breakdown: TriageBreakdown
    reasoning: str


# ---------------------------------------------------------------- sub-scorers
def score_virality(post: Post, config: TriageConfig) -> ViralityBreakdown:
    reach = _clamp01(
        math.log1p(post.engagement_count) / math.log1p(config.virality_high_engagement)
    )
    # Floor denominator at 25 so small random likes on a 0-follower account don't explode.
    ratio = post.engagement_count / max(post.author_followers, 25)
    velocity = _clamp01(math.log1p(ratio) / math.log1p(config.virality_high_ratio))
    combined = _clamp01(0.60 * reach + 0.40 * velocity)
    return ViralityBreakdown(
        reach_score=round(reach, 4),
        velocity_score=round(velocity, 4),
        score=round(combined, 4),
    )


def _norm_caption(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _file_size_and_hash(media_path: str | None) -> tuple[int, str] | None:
    if not media_path:
        return None
    p = Path(media_path)
    try:
        size = p.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None
    h = hashlib.sha256()
    try:
        with p.open("rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
    except OSError:
        return None
    return size, h.hexdigest()


def _same_media(path_a: str | None, path_b: str | None) -> bool:
    if not path_a or not path_b:
        return False
    pa, pb = Path(path_a), Path(path_b)
    try:
        if pa.stat().st_size != pb.stat().st_size or pa.stat().st_size == 0:
            return False
    except OSError:
        return False
    fa = _file_size_and_hash(path_a)
    fb = _file_size_and_hash(path_b)
    return fa is not None and fa == fb


def score_source_risk(
    post: Post,
    recent_posts: Sequence[Post],
    config: TriageConfig,
) -> SourceRiskBreakdown:
    age = post.account_age_days
    if age <= config.very_new_account_days:
        age_risk = 1.0 - 0.20 * (age / config.very_new_account_days)
    elif age < config.young_account_max_days:
        span = config.young_account_max_days - config.very_new_account_days
        age_risk = 0.80 * (1.0 - (age - config.very_new_account_days) / span)
    else:
        age_risk = 0.0
    age_risk = _clamp01(age_risk)

    follower_risk = _clamp01(
        1.0 - math.log1p(post.author_followers) / math.log1p(config.established_followers)
    )

    peers = [
        p
        for p in recent_posts
        if p.post_id != post.post_id
        and abs((post.ingested_at - p.ingested_at).total_seconds()) <= config.burst_window_s
    ]

    same_author = sum(1 for p in peers if p.author_handle == post.author_handle)
    norm_cap = _norm_caption(post.caption)
    content_echo = 0
    for p in peers:
        if p.author_handle == post.author_handle:
            continue
        cap_match = len(norm_cap) >= 10 and _norm_caption(p.caption) == norm_cap
        if cap_match or _same_media(post.media_path, p.media_path):
            content_echo += 1

    young_burst = 0
    if post.account_age_days <= 14:
        young_burst = sum(
            1
            for p in peers
            if p.account_age_days <= 14
            and abs((post.ingested_at - p.ingested_at).total_seconds()) <= config.burst_gap_s
        )

    same_author_score = min(1.0, 0.55 * same_author)
    echo_score = min(1.0, 0.70 + 0.15 * (content_echo - 1)) if content_echo >= 1 else 0.0
    if content_echo >= 1 and young_burst >= 1:
        echo_score = min(1.0, echo_score + 0.15)
    burst_score = min(0.85, 0.45 * young_burst)
    timing_risk = _clamp01(max(same_author_score, echo_score, burst_score))

    combined = _clamp01(
        max(
            0.45 * age_risk + 0.25 * follower_risk + 0.30 * timing_risk,
            0.85 * timing_risk,
        )
    )
    return SourceRiskBreakdown(
        age_risk=round(age_risk, 4),
        follower_risk=round(follower_risk, 4),
        timing_risk=round(timing_risk, 4),
        same_author_recent=same_author,
        content_echo_recent=content_echo,
        young_burst_recent=young_burst,
        score=round(combined, 4),
    )


def score_caption_urgency(caption: str, cap: float) -> float:
    """Caption urgency signal, strictly bounded by ``cap``."""
    if not caption or cap <= 0.0:
        return 0.0
    low = caption.lower()
    raw = 0.0
    hits = sum(1 for pat in URGENCY_PATTERNS if pat in low)
    if hits:
        raw += 0.06 + 0.04 * (hits - 1)
    if "!!" in caption or "??" in caption:
        raw += 0.04
    words = [w for w in re.split(r"\W+", caption) if len(w) >= 3 and w.isalpha()]
    if len(words) >= 3:
        upper_ratio = sum(1 for w in words if w.isupper()) / len(words)
        if upper_ratio >= 0.40:
            raw += 0.05
    return round(min(raw, cap), 4)


def score_dimension_anomaly(size: tuple[int, int], cap: float) -> float:
    """Image dimension signal, strictly bounded by ``cap``."""
    if cap <= 0.0:
        return 0.0
    w, h = size
    raw = 0.0
    if (w, h) in DIFFUSION_DIMENSIONS:
        raw += 0.12
    elif min(w, h) < 64:
        raw += 0.06
    if w == h:
        raw += 0.04
    return round(min(raw, cap), 4)


def _contains_ai_marker(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in AI_GENERATOR_MARKERS)


def _inspect_image(path: Path) -> tuple[bool, bool, tuple[int, int] | None, bool]:
    """Return (has_camera_exif, has_ai_marker, dimensions, corrupt)."""
    try:
        with Image.open(path) as img:
            dimensions = img.size
            has_ai = False
            for k, v in (img.info or {}).items():
                if str(k).lower() in AI_INFO_KEYS:
                    has_ai = True
                if isinstance(v, (str, bytes)):
                    s = v.decode("utf-8", "ignore") if isinstance(v, bytes) else v
                    if _contains_ai_marker(s):
                        has_ai = True

            exif = img.getexif()
            make = exif.get(ExifTags.Base.Make)
            model = exif.get(ExifTags.Base.Model)
            software = exif.get(ExifTags.Base.Software)
            dt_orig = exif.get(_DATETIME_ORIGINAL_TAG)
            user_comment = exif.get(_USER_COMMENT_TAG)
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                dt_orig = dt_orig or exif_ifd.get(_DATETIME_ORIGINAL_TAG)
                user_comment = user_comment or exif_ifd.get(_USER_COMMENT_TAG)
            except Exception:  # noqa: BLE001
                pass

            for val in (make, model, software, user_comment):
                if val is not None:
                    s = val.decode("utf-8", "ignore") if isinstance(val, bytes) else str(val)
                    if _contains_ai_marker(s):
                        has_ai = True

            has_camera_exif = bool((make or model) or dt_orig)
            return has_camera_exif, has_ai, dimensions, False
    except (UnidentifiedImageError, OSError, ValueError):
        return False, False, None, True


def _inspect_video_bytes(path: Path) -> tuple[bool, bool]:
    """Lightweight header check on video file: returns (valid_container, has_ai_marker)."""
    try:
        with path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return False, False
    if not head:
        return False, False
    # Common container signatures: ISO-BMFF/MP4/MOV ('ftyp'), WebM/MKV (0x1A45DFA3), AVI ('RIFF')
    valid_container = (
        b"ftyp" in head[:64]
        or head.startswith(b"\x1a\x45\xdf\xa3")
        or (head.startswith(b"RIFF") and b"AVI " in head[:16])
    )
    text_view = head.decode("latin-1", "ignore")
    has_ai = _contains_ai_marker(text_view)
    return valid_container, has_ai


def score_media_risk(post: Post, config: TriageConfig) -> MediaRiskBreakdown:
    urgency = score_caption_urgency(post.caption, config.caption_urgency_cap)

    if post.media_type is MediaType.TEXT:
        base = 0.05
        total = _clamp01(base + urgency)
        return MediaRiskBreakdown(
            base_risk=base,
            metadata_signal=0.0,
            dimension_bonus=0.0,
            caption_urgency_bonus=urgency,
            score=round(total, 4),
        )

    if not post.media_path:
        total = _clamp01(0.75 + urgency)
        return MediaRiskBreakdown(
            base_risk=0.75,
            metadata_signal=0.0,
            dimension_bonus=0.0,
            caption_urgency_bonus=urgency,
            file_missing_or_corrupt=True,
            score=round(total, 4),
        )

    path = Path(post.media_path)
    try:
        exists_nonempty = path.is_file() and path.stat().st_size > 0
    except OSError:
        exists_nonempty = False

    if not exists_nonempty:
        total = _clamp01(0.75 + urgency)
        return MediaRiskBreakdown(
            base_risk=0.75,
            metadata_signal=0.0,
            dimension_bonus=0.0,
            caption_urgency_bonus=urgency,
            file_missing_or_corrupt=True,
            score=round(total, 4),
        )

    if post.media_type is MediaType.IMAGE:
        has_exif, has_ai, dims, corrupt = _inspect_image(path)
        if corrupt or dims is None:
            total = _clamp01(0.75 + urgency)
            return MediaRiskBreakdown(
                base_risk=0.75,
                metadata_signal=0.0,
                dimension_bonus=0.0,
                caption_urgency_bonus=urgency,
                file_missing_or_corrupt=True,
                score=round(total, 4),
            )
        base = 0.20 if not has_exif else 0.15
        if has_ai:
            meta_sig = 0.68
        elif has_exif:
            meta_sig = 0.0
        else:
            meta_sig = 0.42
        dim_bonus = score_dimension_anomaly(dims, config.dimension_cap)
        total = _clamp01(base + meta_sig + dim_bonus + urgency)
        return MediaRiskBreakdown(
            base_risk=base,
            metadata_signal=meta_sig,
            dimension_bonus=dim_bonus,
            caption_urgency_bonus=urgency,
            has_camera_exif=has_exif,
            has_ai_marker=has_ai,
            dimensions=dims,
            score=round(total, 4),
        )

    # MediaType.VIDEO
    valid_container, has_ai = _inspect_video_bytes(path)
    base = 0.55
    if has_ai:
        meta_sig = 0.35
    elif not valid_container:
        meta_sig = 0.15
    else:
        meta_sig = 0.0
    total = _clamp01(base + meta_sig + urgency)
    return MediaRiskBreakdown(
        base_risk=base,
        metadata_signal=meta_sig,
        dimension_bonus=0.0,
        caption_urgency_bonus=urgency,
        has_ai_marker=has_ai,
        file_missing_or_corrupt=not valid_container,
        score=round(total, 4),
    )


# ---------------------------------------------------------------- fusion
def compute_safeguard_floor(
    source: float,
    media: float,
    virality: float,
    *,
    knee: float,
    slope: float,
) -> float:
    """Explicit single-signal safeguard floor.

    Formula:
        s_max = max(source, media, virality)
        safeguard_floor = clamp01(slope * max(0.0, s_max - knee))
    """
    s_max = max(source, media, virality)
    if s_max <= knee:
        return 0.0
    return round(_clamp01(slope * (s_max - knee)), 4)


def evaluate_triage(
    post: Post,
    recent_posts: Sequence[Post] = (),
    config: TriageConfig | None = None,
) -> TriageDecision:
    cfg = config or TriageConfig.from_settings()
    virality = score_virality(post, cfg)
    source = score_source_risk(post, recent_posts, cfg)
    media = score_media_risk(post, cfg)

    weight_sum = cfg.weight_source + cfg.weight_media + cfg.weight_virality
    if weight_sum <= 0.0:
        weighted = 0.0
    else:
        weighted = _clamp01(
            (
                cfg.weight_source * source.score
                + cfg.weight_media * media.score
                + cfg.weight_virality * virality.score
            )
            / weight_sum
        )
    weighted = round(weighted, 4)

    safeguard = compute_safeguard_floor(
        source.score,
        media.score,
        virality.score,
        knee=cfg.safeguard_knee,
        slope=cfg.safeguard_slope,
    )
    final_score = round(_clamp01(max(weighted, safeguard)), 4)
    status = (
        PipelineStatus.INVESTIGATING
        if final_score >= cfg.threshold
        else PipelineStatus.TRIAGED_SAFE
    )

    pillars: dict[Literal["source", "media", "virality"], float] = {
        "source": source.score,
        "media": media.score,
        "virality": virality.score,
    }
    dominant = max(pillars, key=lambda k: pillars[k])
    cmp_op = ">=" if status is PipelineStatus.INVESTIGATING else "<"
    via = "safeguard" if safeguard > weighted else "weighted"
    reasoning = (
        f"triage_score={final_score:.4f} ({via}) {cmp_op} {cfg.threshold:.2f} -> {status.value} "
        f"[source={source.score:.2f}, media={media.score:.2f}, virality={virality.score:.2f}]"
    )
    return TriageDecision(
        score=final_score,
        status=status,
        threshold=cfg.threshold,
        weighted_score=weighted,
        safeguard_floor=safeguard,
        dominant_signal=dominant,
        breakdown=TriageBreakdown(virality=virality, source=source, media=media),
        reasoning=reasoning,
    )

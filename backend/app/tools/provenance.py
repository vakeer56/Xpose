"""Provenance forensic tool (perceptual-hash near-duplicate & edited-copy graph).

Index & guarantee (8 bands x 8 bits)
------------------------------------
Each 64-bit ``imagehash.dhash`` (16 hex chars) is split into 8 disjoint 8-bit band
tokens (``["b0:xx", ..., "b7:xx"]``) stored in ``media_fingerprints`` with a multikey
index on ``(bands, ingested_at)`` and an index on ``(sha256, ingested_at)``.

By the pigeonhole principle, any two 64-bit hashes with Hamming distance ``d <= 7``
differ in at most 7 bands and are therefore **guaranteed** to share at least one band.
Candidates returned by the bounded indexed query (``.limit(provenance_max_candidates)``)
are verified in Python using the exact 64-bit Hamming distance:
* ``0 <= d <= provenance_duplicate_max_dist`` (default 2) -> ``DUPLICATE``
* ``provenance_duplicate_max_dist < d <= provenance_edited_max_dist`` (default 3..7)
  -> ``EDITED_COPY``

Scoring policy
--------------
Authentic content is frequently reshared, so duplicate media is NEVER given a high
fake score on its own. Duplicates receive a high score only when combined with:
1. A conflicting caption (recontextualization / misleading context), or
2. Coordinated amplification across several young accounts (``>= provenance_min_young_accounts``).
Otherwise duplicates return a neutral score (``0.50``) and surface the duplicate/cluster
metadata as a campaign signal in ``details``.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image
from pymongo import ASCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.config import Settings, get_settings
from app.db import Collections
from app.models import MediaType, Post, ProvenanceEdge, ProvenanceRelation, ToolResult
from app.tools._media import extract_video_frames, load_rgb_image

_WORD_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_RECENCY_WORDS = frozenset({"today", "tonight", "now", "breaking", "live", "just"})
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "you", "our", "out", "all", "can", "her", "his", "its",
    "they", "them", "into", "over", "after", "before", "about", "what", "when", "where",
    "who", "will", "just", "look", "see", "watch", "photo", "image", "video", "clip",
    "post", "shared", "sharing", "forward", "forwarding", "forwarded", "repost", "via",
})


def compute_sha256(path: Path) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def dhash_hex(img: Image.Image) -> str:
    """Compute a canonical 16-char (64-bit) lowercase hex dHash via ``imagehash``."""
    h = imagehash.dhash(img, hash_size=8)
    return f"{int(str(h), 16):016x}"


def bands_8x8(hex64: str) -> list[str]:
    """Split a 16-char (64-bit) hex hash into 8 disjoint 8-bit band tokens."""
    if len(hex64) != 16:
        raise ValueError(f"Expected 16-char 64-bit hex hash, got {hex64!r}")
    low = hex64.lower()
    return [f"b{i}:{low[2 * i : 2 * i + 2]}" for i in range(8)]


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Exact 64-bit Hamming distance between two 16-char hex hashes."""
    xor_val = (int(hex_a, 16) ^ int(hex_b, 16)) & ((1 << 64) - 1)
    return xor_val.bit_count()


def min_hash_distance(hashes_a: list[str], hashes_b: list[str]) -> int | None:
    if not hashes_a or not hashes_b:
        return None
    return min(hamming_distance(a, b) for a in hashes_a for b in hashes_b)


def _substantive_tokens(caption: str) -> set[str]:
    words = _WORD_RE.findall(caption.lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def captions_conflict(caption_a: str, caption_b: str) -> bool:
    """Return True when two captions make materially incompatible contextual claims.

    Short/empty forwarding captions (fewer than 3 substantive tokens) are treated as
    benign reshares unless they introduce an explicit year vs. 'today/breaking' clash.
    """
    a_low, b_low = caption_a.lower(), caption_b.lower()
    years_a = set(_YEAR_RE.findall(a_low))
    years_b = set(_YEAR_RE.findall(b_low))
    recency_a = bool( set(_WORD_RE.findall(a_low)) & _RECENCY_WORDS )
    recency_b = bool( set(_WORD_RE.findall(b_low)) & _RECENCY_WORDS )

    if years_a and years_b and years_a.isdisjoint(years_b):
        return True
    if (years_a and recency_b and not years_b) or (years_b and recency_a and not years_a):
        return True

    toks_a = _substantive_tokens(caption_a)
    toks_b = _substantive_tokens(caption_b)
    if len(toks_a) < 3 or len(toks_b) < 3:
        return False

    union = toks_a | toks_b
    jaccard = len(toks_a & toks_b) / len(union)
    return jaccard < 0.15


def _time_window_clause(anchor: datetime, window_hours: float) -> dict[str, Any]:
    lo_dt = anchor - timedelta(hours=max(window_hours, 0.1))
    hi_dt = anchor + timedelta(minutes=5)
    lo_iso = (lo_dt - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")
    hi_iso = (hi_dt + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$or": [
            {"ingested_at": {"$gte": lo_iso, "$lte": hi_iso}},
            {"ingested_at": {"$gte": lo_dt, "$lte": hi_dt}},
        ]
    }


def _build_lookup_query(
    post: Post,
    *,
    sha256: str,
    bands: list[str],
    window_hours: float,
) -> dict[str, Any]:
    index_clauses: list[dict[str, Any]] = [{"sha256": sha256}]
    if bands:
        index_clauses.append({"bands": {"$in": bands}})
    return {
        "$and": [
            {"post_id": {"$ne": post.post_id}},
            _time_window_clause(post.ingested_at, window_hours),
            {"$or": index_clauses} if len(index_clauses) > 1 else index_clauses[0],
        ]
    }


def _order_edge_pair(post: Post, cand: dict[str, Any]) -> tuple[str, str]:
    cand_id = str(cand["post_id"])
    raw_ts = cand.get("ingested_at")
    cand_dt: datetime | None = None
    if isinstance(raw_ts, datetime):
        cand_dt = raw_ts
    elif isinstance(raw_ts, str):
        try:
            cand_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError:
            cand_dt = None

    if cand_dt is not None and cand_dt != post.ingested_at:
        return (cand_id, post.post_id) if cand_dt < post.ingested_at else (post.post_id, cand_id)
    return (cand_id, post.post_id) if cand_id < post.post_id else (post.post_id, cand_id)


async def run(
    post: Post,
    *,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
) -> ToolResult:
    """Compute perceptual/exact fingerprints, run bounded indexed lookup, and record edges."""
    s = settings or get_settings()

    if post.media_type is MediaType.TEXT:
        return ToolResult(
            score=0.50,
            finding="Text-only post; media provenance hashing is not applicable.",
            reliability=0.0,
            details={"applicable": False, "media_type": "text"},
        )

    if not post.media_path:
        return ToolResult(
            score=0.50,
            finding="No media file attached; provenance check unavailable.",
            reliability=0.0,
            details={"applicable": True, "error": "missing_media_path"},
        )

    path = Path(post.media_path)
    sha256 = compute_sha256(path)
    if sha256 is None:
        return ToolResult(
            score=0.50,
            finding="Media file is missing or empty; provenance check unavailable.",
            reliability=0.0,
            details={"applicable": True, "error": "missing_or_empty_file"},
        )

    dhashes: list[str] = []
    if post.media_type is MediaType.IMAGE:
        img = load_rgb_image(path)
        if img is not None:
            dhashes = [dhash_hex(img)]
    else:
        frames = extract_video_frames(path, max_frames=s.classifier_video_frames)
        dhashes = list(dict.fromkeys(dhash_hex(f) for f in frames))

    bands = sorted({b for h in dhashes for b in bands_8x8(h)})

    target_db = db if db is not None else appdb.get_db(s)
    query = _build_lookup_query(
        post,
        sha256=sha256,
        bands=bands,
        window_hours=s.provenance_window_hours,
    )
    cursor = (
        target_db[Collections.MEDIA_FINGERPRINTS]
        .find(query, {"_id": 0})
        .sort([("ingested_at", ASCENDING)])
        .limit(s.provenance_max_candidates)
    )
    candidates = await cursor.to_list(length=s.provenance_max_candidates)

    # Persist current post's fingerprint for subsequent lookups (idempotent upsert)
    fp_doc = {
        "post_id": post.post_id,
        "sha256": sha256,
        "dhashes": dhashes,
        "bands": bands,
        "media_type": post.media_type.value,
        "platform_type": post.platform_type.value,
        "author_handle": post.author_handle,
        "account_age_days": post.account_age_days,
        "caption": post.caption,
        "ingested_at": post.model_dump(mode="json")["ingested_at"],
    }
    await target_db[Collections.MEDIA_FINGERPRINTS].update_one(
        {"post_id": post.post_id},
        {"$set": fp_doc},
        upsert=True,
    )

    duplicates: list[tuple[dict[str, Any], int]] = []
    edited_copies: list[tuple[dict[str, Any], int]] = []

    for cand in candidates:
        if cand.get("post_id") == post.post_id:
            continue
        if cand.get("sha256") == sha256:
            dist: int | None = 0
        else:
            cand_hashes = [str(h) for h in (cand.get("dhashes") or []) if len(str(h)) == 16]
            dist = min_hash_distance(dhashes, cand_hashes)

        if dist is None or dist > s.provenance_edited_max_dist:
            continue

        relation = (
            ProvenanceRelation.DUPLICATE
            if dist <= s.provenance_duplicate_max_dist
            else ProvenanceRelation.EDITED_COPY
        )
        src_id, tgt_id = _order_edge_pair(post, cand)
        edge = ProvenanceEdge(
            source_post=src_id,
            target_post=tgt_id,
            hash_distance=dist,
            relation=relation,
        )
        await target_db[Collections.PROVENANCE_EDGES].update_one(
            {"source_post": src_id, "target_post": tgt_id},
            {"$setOnInsert": edge.model_dump(mode="json")},
            upsert=True,
        )

        if relation is ProvenanceRelation.DUPLICATE:
            duplicates.append((cand, dist))
        else:
            edited_copies.append((cand, dist))

    base_details: dict[str, Any] = {
        "applicable": True,
        "sha256": sha256,
        "dhashes": dhashes,
        "band_count": len(bands),
        "candidates_checked": len(candidates),
        "max_candidates_limit": s.provenance_max_candidates,
        "duplicate_count": len(duplicates),
        "edited_copy_count": len(edited_copies),
    }

    if not duplicates and not edited_copies:
        return ToolResult(
            score=0.50,
            finding="First appearance of this media in the lookback window; no prior provenance matches.",
            reliability=0.15,
            details={**base_details, "first_seen": True, "campaign_signal": False},
        )

    # Gather cluster statistics across current post + matched duplicates
    authors_age: dict[str, int] = {post.author_handle: post.account_age_days}
    platforms: set[str] = {post.platform_type.value}
    conflicting_peers: list[str] = []
    for cand, _dist in duplicates:
        handle = str(cand.get("author_handle") or "")
        age = int(cand.get("account_age_days", 9999))
        if handle:
            authors_age[handle] = min(authors_age.get(handle, age), age)
        if cand.get("platform_type"):
            platforms.add(str(cand["platform_type"]))
        if captions_conflict(post.caption, str(cand.get("caption") or "")):
            conflicting_peers.append(str(cand["post_id"]))

    young_authors = [
        h for h, age in authors_age.items() if age <= s.provenance_young_account_days
    ]
    cluster_details = {
        **base_details,
        "first_seen": False,
        "distinct_authors": len(authors_age),
        "distinct_platforms": sorted(platforms),
        "young_account_count": len(young_authors),
        "conflicting_caption_posts": conflicting_peers,
    }

    # Only accuse current post of being a perceptually altered copy when it has NO exact/near
    # duplicate match in history (otherwise an unmodified reshare of an original would be blamed
    # for someone else's edited derivative).
    if edited_copies and not duplicates:
        best_cand, best_dist = min(edited_copies, key=lambda item: item[1])
        return ToolResult(
            score=0.80,
            finding=(
                f"Media is a perceptually altered copy of earlier post "
                f"{str(best_cand['post_id'])[:8]} (dHash Hamming distance={best_dist}/64)."
            ),
            reliability=0.78,
            details={
                **cluster_details,
                "campaign_signal": len(young_authors) >= 2,
                "closest_edited_post": best_cand["post_id"],
                "closest_edited_distance": best_dist,
            },
        )

    if conflicting_peers:
        return ToolResult(
            score=0.78,
            finding=(
                f"Duplicate media reused with a conflicting caption compared to earlier post "
                f"{conflicting_peers[0][:8]} (possible out-of-context reuse)."
            ),
            reliability=0.75,
            details={**cluster_details, "campaign_signal": len(young_authors) >= 2},
        )

    if len(young_authors) >= s.provenance_min_young_accounts:
        return ToolResult(
            score=0.76,
            finding=(
                f"Identical media amplified across {len(young_authors)} young accounts "
                f"(<= {s.provenance_young_account_days}d old) on {', '.join(sorted(platforms))}."
            ),
            reliability=0.75,
            details={**cluster_details, "campaign_signal": True},
        )

    # Benign reshare / insufficient coordination evidence -> neutral score, surface campaign signal
    return ToolResult(
        score=0.50,
        finding=(
            f"Media matches {len(duplicates)} prior post(s) with no conflicting caption or "
            "multi-account bot coordination (authentic content is commonly reshared)."
        ),
        reliability=0.25,
        details={
            **cluster_details,
            "campaign_signal": len(duplicates) >= 1 and len(authors_age) >= 2,
            "reshare_classification": "benign_or_unconfirmed_reshare",
        },
    )

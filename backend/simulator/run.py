"""Feed simulator runner.

Usage (from backend/):
    uv run python -m simulator.run [--manifest PATH] [--interval S] [--limit N] [--reset]

Plans a feed from the manifest, then streams one feed event every ``interval``
seconds. A campaign is one event: a burst of posts ``burst`` seconds apart.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import re
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from pymongo import ASCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.config import get_settings
from app.models import PlatformType, Post, new_id
from eval.schemas import GROUND_TRUTH_COLLECTION, GroundTruth
from simulator.config import SimSettings, get_sim_settings
from simulator.identities import Account, AccountFactory, engagement
from simulator.manifest import PLATFORMS_FOR_MEDIA, ManifestRow, load_manifest

log = logging.getLogger("simulator")

FEED_FILE_RE = re.compile(r"^[0-9a-f]{32}(\.[a-z0-9]+)?$")


@dataclass(frozen=True)
class PlannedPost:
    row: ManifestRow
    account: Account
    platform_type: PlatformType
    engagement_count: int


@dataclass(frozen=True)
class FeedEvent:
    posts: list[PlannedPost]
    campaign_id: str | None = None


# ---------------------------------------------------------------- planning (pure)
def _rotate_platforms(row: ManifestRow, n: int) -> list[PlatformType]:
    allowed = PLATFORMS_FOR_MEDIA[row.media_type]
    start = allowed.index(row.platform_type)
    return [allowed[(start + i) % len(allowed)] for i in range(n)]


def plan_feed(
    rows: list[ManifestRow], *, rng: random.Random, pool_size: int, campaign_copies: int
) -> list[FeedEvent]:
    factory = AccountFactory(rng)
    pool = factory.organic_pool(pool_size)

    events: list[FeedEvent] = []
    campaigns: dict[str, list[ManifestRow]] = {}
    for row in rows:
        if row.campaign_id:
            campaigns.setdefault(row.campaign_id, []).append(row)
            continue
        acct = rng.choice(pool)
        events.append(FeedEvent([PlannedPost(
            row, acct, row.platform_type, engagement(rng, acct.followers))]))

    for cid, crows in campaigns.items():
        if len(crows) == 1:  # single row -> N byte-identical copies across fitting platforms
            row = crows[0]
            pairs = list(zip([row] * campaign_copies, _rotate_platforms(row, campaign_copies)))
        else:  # grouped rows -> each posted once on its own platform
            pairs = [(r, r.platform_type) for r in crows]
        posts = []
        for row, platform in pairs:
            acct = factory.campaign()
            posts.append(PlannedPost(row, acct, platform, engagement(rng, acct.followers)))
        events.append(FeedEvent(posts, campaign_id=cid))

    rng.shuffle(events)
    return events


# ---------------------------------------------------------------- side effects
async def ensure_sim_indexes(db: AsyncDatabase) -> None:
    await appdb.ensure_indexes(db)
    await db[GROUND_TRUTH_COLLECTION].create_index([("post_id", ASCENDING)], unique=True)


async def reset(db: AsyncDatabase, feed_dir: Path) -> int:
    """Clear posts, ground_truth and simulator-created files in feed_dir."""
    await db[appdb.Collections.POSTS].delete_many({})
    await db[GROUND_TRUTH_COLLECTION].delete_many({})
    removed = 0
    if feed_dir.is_dir():
        for p in feed_dir.iterdir():
            if p.is_file() and FEED_FILE_RE.match(p.name):  # only files we created
                p.unlink()
                removed += 1
    return removed


async def insert_post(db: AsyncDatabase, feed_dir: Path, planned: PlannedPost) -> Post:
    row = planned.row
    post_id = new_id()  # random UUID4 (hex)
    media_path = None
    if row.path is not None:
        feed_dir.mkdir(parents=True, exist_ok=True)
        dest = feed_dir / f"{post_id}{row.path.suffix.lower()}"
        shutil.copyfile(row.path, dest)  # byte-identical, keeps embedded metadata
        media_path = str(dest)

    post = Post(
        post_id=post_id,
        platform_type=planned.platform_type,
        author_handle=planned.account.handle,
        author_followers=planned.account.followers,
        account_age_days=planned.account.account_age_days,
        caption=row.caption,
        media_path=media_path,
        media_type=row.media_type,
        engagement_count=planned.engagement_count,
    )
    gt = GroundTruth(
        post_id=post_id, label=row.label, fake_type=row.fake_type, is_fake=row.is_fake,
        campaign_id=row.campaign_id, generator=row.generator, split=row.split,
        source_file=row.file or None,
    )
    await db[appdb.Collections.POSTS].insert_one(post.model_dump(mode="json"))
    await db[GROUND_TRUTH_COLLECTION].insert_one(gt.model_dump(mode="json"))
    return post


async def stream(
    events: list[FeedEvent],
    db: AsyncDatabase,
    feed_dir: Path,
    *,
    interval: float,
    burst: float,
    limit: int | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[Post]:
    inserted: list[Post] = []
    for ei, event in enumerate(events):
        if ei > 0:
            await sleep(interval)
        for pi, planned in enumerate(event.posts):
            if limit is not None and len(inserted) >= limit:
                return inserted
            if pi > 0:
                await sleep(burst)
            post = await insert_post(db, feed_dir, planned)
            inserted.append(post)
            tag = f" [campaign {event.campaign_id} {pi + 1}/{len(event.posts)}]" if event.campaign_id else ""
            log.info("posted %s %-9s %-24s%s", post.post_id[:8], post.platform_type.value,
                     post.author_handle, tag)
    return inserted


# ---------------------------------------------------------------- CLI
async def main_async(args: argparse.Namespace, sim_settings: SimSettings) -> int:
    rows = load_manifest(args.manifest)
    rng = random.Random(args.seed)
    events = plan_feed(rows, rng=rng, pool_size=sim_settings.sim_account_pool,
                       campaign_copies=args.copies)
    total = sum(len(e.posts) for e in events)
    log.info("planned %d posts in %d events (%d campaigns) from %s",
             total, len(events), sum(1 for e in events if e.campaign_id), args.manifest)

    db = appdb.get_db(get_settings())
    try:
        await ensure_sim_indexes(db)
        if args.reset:
            removed = await reset(db, sim_settings.sim_feed_dir)
            log.warning("reset: cleared posts, ground_truth and %d feed files", removed)
        posts = await stream(events, db, sim_settings.sim_feed_dir, interval=args.interval,
                             burst=args.burst, limit=args.limit)
        log.info("done: inserted %d posts", len(posts))
    finally:
        await appdb.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    s = get_sim_settings()
    ap = argparse.ArgumentParser(description="Stream simulated posts into MongoDB.")
    ap.add_argument("--manifest", type=Path, default=s.sim_manifest)
    ap.add_argument("--interval", type=float, default=s.sim_interval_s)
    ap.add_argument("--burst", type=float, default=s.sim_campaign_burst_s)
    ap.add_argument("--copies", type=int, default=s.sim_campaign_copies)
    ap.add_argument("--seed", type=int, default=s.sim_seed)
    ap.add_argument("--limit", type=int, default=None, help="stop after N posts")
    ap.add_argument("--reset", action="store_true",
                    help="DESTRUCTIVE: clear posts, ground_truth and data/feed first")
    args = ap.parse_args(argv)
    if args.copies < 2:
        ap.error("--copies must be >= 2")
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(message)s")
    return asyncio.run(main_async(args, s))


if __name__ == "__main__":
    raise SystemExit(main())

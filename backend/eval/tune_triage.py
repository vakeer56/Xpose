"""Sweep triage thresholds on a labeled split (default: dev) and report recall/pass-through.

EVALUATION ONLY: joins ``posts`` with ``ground_truth``. Never imported by ``app/``.

Usage (from backend/):
    uv run python -m eval.tune_triage [--split dev] [--min 0.10] [--max 0.80] [--step 0.05]
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app import db as appdb
from app.config import get_settings
from app.db import Collections
from app.models import Post
from app.triage import TriageConfig, evaluate_triage
from eval.schemas import GROUND_TRUTH_COLLECTION, GroundTruth


@dataclass(frozen=True)
class ScoredItem:
    post_id: str
    score: float
    is_fake: bool
    fake_type: str | None
    split: str | None


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    total: int
    fakes: int
    authentic: int
    tp: int
    fp: int
    fn: int
    tn: int
    recall: float
    pass_through: float
    auth_pass_rate: float


def build_threshold_grid(low: float = 0.10, high: float = 0.80, step: float = 0.05) -> list[float]:
    if step <= 0:
        raise ValueError("step must be > 0")
    if low > high:
        raise ValueError("low must be <= high")
    n = int(round((high - low) / step))
    grid = [round(min(1.0, max(0.0, low + i * step)), 4) for i in range(n + 1)]
    return sorted(set(grid))


def score_posts_for_eval(
    posts: Sequence[Post],
    ground_truth: Mapping[str, GroundTruth],
    *,
    split: str | None = "dev",
    config: TriageConfig | None = None,
    use_stored_scores: bool = False,
) -> list[ScoredItem]:
    """Score posts (preserving full-stream burst context) and filter to ``split``."""
    cfg = config or TriageConfig.from_settings()
    ordered = sorted(posts, key=lambda p: p.ingested_at)

    items: list[ScoredItem] = []
    for post in ordered:
        gt = ground_truth.get(post.post_id)
        if gt is None:
            continue
        if split and split != "all" and gt.split != split:
            continue

        if use_stored_scores and post.triage_score is not None:
            score = post.triage_score
        else:
            peers = [
                p
                for p in ordered
                if p.post_id != post.post_id
                and abs((post.ingested_at - p.ingested_at).total_seconds()) <= cfg.burst_window_s
            ]
            score = evaluate_triage(post, peers, cfg).score

        items.append(
            ScoredItem(
                post_id=post.post_id,
                score=score,
                is_fake=gt.is_fake,
                fake_type=gt.fake_type,
                split=gt.split,
            )
        )
    return items


def sweep_thresholds(
    items: Sequence[ScoredItem],
    thresholds: Sequence[float],
) -> list[SweepPoint]:
    total = len(items)
    fakes = sum(1 for x in items if x.is_fake)
    authentic = total - fakes

    points: list[SweepPoint] = []
    for t in thresholds:
        tp = sum(1 for x in items if x.is_fake and x.score >= t)
        fp = sum(1 for x in items if (not x.is_fake) and x.score >= t)
        fn = fakes - tp
        tn = authentic - fp
        recall = (tp / fakes) if fakes else 1.0
        pass_through = ((tp + fp) / total) if total else 0.0
        auth_pass = (fp / authentic) if authentic else 0.0
        points.append(
            SweepPoint(
                threshold=round(t, 4),
                total=total,
                fakes=fakes,
                authentic=authentic,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                recall=round(recall, 4),
                pass_through=round(pass_through, 4),
                auth_pass_rate=round(auth_pass, 4),
            )
        )
    return points


def recommend_threshold(
    points: Sequence[SweepPoint],
    *,
    target_recall: float = 0.95,
) -> SweepPoint | None:
    """Highest threshold (lowest pass-through) meeting ``target_recall`` (or max recall)."""
    if not points:
        return None
    eligible = [p for p in points if p.recall >= target_recall]
    if eligible:
        return max(eligible, key=lambda p: (p.threshold, -p.pass_through))
    best_recall = max(p.recall for p in points)
    top = [p for p in points if p.recall == best_recall]
    return max(top, key=lambda p: p.threshold)


def recall_by_fake_type(items: Sequence[ScoredItem], threshold: float) -> dict[str, tuple[int, int]]:
    """Return {fake_type: (caught, total)} at ``threshold``."""
    totals: Counter[str] = Counter()
    caught: Counter[str] = Counter()
    for x in items:
        if not x.is_fake:
            continue
        ft = x.fake_type or "unknown"
        totals[ft] += 1
        if x.score >= threshold:
            caught[ft] += 1
    return {ft: (caught[ft], totals[ft]) for ft in sorted(totals)}


def format_sweep_report(
    items: Sequence[ScoredItem],
    points: Sequence[SweepPoint],
    *,
    split: str,
    target_recall: float = 0.95,
    current_threshold: float = 0.38,
) -> str:
    if not items:
        return f"No labeled posts found for split={split!r}."

    fakes = sum(1 for x in items if x.is_fake)
    auth = len(items) - fakes
    rec = recommend_threshold(points, target_recall=target_recall)

    lines = [
        f"Triage threshold sweep (split={split}, total={len(items)}, fake={fakes}, authentic={auth})",
        "",
        f"{'thresh':>7}  {'recall':>8}  {'pass_thru':>9}  {'auth_pass':>9}  {'TP':>4}  {'FP':>4}  {'FN':>4}  note",
        "-" * 68,
    ]
    for p in points:
        notes: list[str] = []
        if abs(p.threshold - current_threshold) < 1e-6:
            notes.append("current")
        if rec is not None and abs(p.threshold - rec.threshold) < 1e-6:
            notes.append(f"recommended (target_recall>={target_recall:.2f})")
        lines.append(
            f"{p.threshold:7.2f}  {p.recall:7.1%}  {p.pass_through:8.1%}  "
            f"{p.auth_pass_rate:8.1%}  {p.tp:4d}  {p.fp:4d}  {p.fn:4d}  {', '.join(notes)}"
        )

    if rec is not None:
        lines.append("")
        lines.append(
            f"Recommended threshold: {rec.threshold:.2f} "
            f"(fake recall={rec.recall:.1%}, overall pass-through={rec.pass_through:.1%})"
        )
        by_ft = recall_by_fake_type(items, rec.threshold)
        if by_ft:
            parts = [f"{ft}={c}/{tot}" for ft, (c, tot) in by_ft.items()]
            lines.append("Per-fake_type recall @ recommended: " + ", ".join(parts))
    return "\n".join(lines)


async def _run_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    cfg = TriageConfig.from_settings(settings)
    db = appdb.get_db(settings)
    try:
        raw_posts = await db[Collections.POSTS].find({}, {"_id": 0}).to_list(length=None)
        raw_gt = await db[GROUND_TRUTH_COLLECTION].find({}, {"_id": 0}).to_list(length=None)
    finally:
        await appdb.close()

    posts = [Post.model_validate(d) for d in raw_posts]
    gt_map = {d["post_id"]: GroundTruth.model_validate(d) for d in raw_gt}

    grid = build_threshold_grid(args.min_threshold, args.max_threshold, args.step)
    if round(cfg.threshold, 4) not in grid:
        grid = sorted({*grid, round(cfg.threshold, 4)})

    items = score_posts_for_eval(
        posts,
        gt_map,
        split=args.split,
        config=cfg,
        use_stored_scores=args.use_stored,
    )
    points = sweep_thresholds(items, grid)
    print(
        format_sweep_report(
            items,
            points,
            split=args.split,
            target_recall=args.target_recall,
            current_threshold=cfg.threshold,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--min", dest="min_threshold", type=float, default=0.10)
    ap.add_argument("--max", dest="max_threshold", type=float, default=0.80)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument(
        "--use-stored",
        action="store_true",
        help="use stored posts.triage_score instead of re-evaluating with current TriageConfig",
    )
    args = ap.parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

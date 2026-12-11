from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.models import MediaType, PlatformType, Post, VerdictLabel
from app.triage import TriageConfig
from eval.schemas import GroundTruth
from eval.tune_triage import (
    ScoredItem,
    build_threshold_grid,
    format_sweep_report,
    recall_by_fake_type,
    recommend_threshold,
    score_posts_for_eval,
    sweep_thresholds,
)

BASE_TIME = datetime(2026, 12, 11, 10, 0, 0, tzinfo=timezone.utc)


def test_sweep_metrics_and_recommendation():
    items = [
        ScoredItem("f1", score=0.72, is_fake=True, fake_type="ai_generated", split="dev"),
        ScoredItem("f2", score=0.41, is_fake=True, fake_type="misleading_context", split="dev"),
        ScoredItem("a1", score=0.14, is_fake=False, fake_type=None, split="dev"),
        ScoredItem("a2", score=0.36, is_fake=False, fake_type=None, split="dev"),
    ]
    grid = build_threshold_grid(0.30, 0.50, 0.10)
    assert grid == [0.3, 0.4, 0.5]

    pts = sweep_thresholds(items, grid)
    by_t = {p.threshold: p for p in pts}

    # At 0.30: both fakes caught (TP=2), a2 passes (FP=1) -> recall=1.0, pass_through=3/4
    assert by_t[0.3].recall == 1.0
    assert by_t[0.3].pass_through == 0.75
    assert by_t[0.3].auth_pass_rate == 0.5

    # At 0.40: both fakes caught (TP=2), zero authentic pass (FP=0) -> recall=1.0, pass_through=0.5
    assert by_t[0.4].recall == 1.0
    assert by_t[0.4].pass_through == 0.5
    assert by_t[0.4].auth_pass_rate == 0.0

    # At 0.50: f2 missed (TP=1, FN=1) -> recall=0.5
    assert by_t[0.5].recall == 0.5
    assert by_t[0.5].fn == 1

    rec = recommend_threshold(pts, target_recall=0.95)
    assert rec is not None and rec.threshold == 0.4

    by_ft = recall_by_fake_type(items, 0.5)
    assert by_ft == {"ai_generated": (1, 1), "misleading_context": (0, 1)}

    report = format_sweep_report(items, pts, split="dev", target_recall=0.95, current_threshold=0.4)
    assert "Recommended threshold: 0.40" in report
    assert "ai_generated=1/1" in report


def test_score_posts_for_eval_filters_split_while_keeping_stream_context():
    # A dev post in a bot burst with a test post still sees the test post in its 30s burst window
    p_dev = Post(
        post_id="dev1",
        platform_type=PlatformType.SOCIAL,
        author_handle="@bot_a",
        author_followers=10,
        account_age_days=1,
        caption="BREAKING: identical coordinated message",
        media_type=MediaType.TEXT,
        ingested_at=BASE_TIME,
    )
    p_test = Post(
        post_id="test1",
        platform_type=PlatformType.MESSAGING,
        author_handle="@bot_b",
        author_followers=8,
        account_age_days=2,
        caption="BREAKING: identical coordinated message",
        media_type=MediaType.TEXT,
        ingested_at=BASE_TIME + timedelta(seconds=1),
    )
    gt = {
        "dev1": GroundTruth(
            post_id="dev1",
            label=VerdictLabel.MISLEADING_CONTEXT,
            fake_type="misleading_context",
            is_fake=True,
            split="dev",
        ),
        "test1": GroundTruth(
            post_id="test1",
            label=VerdictLabel.MISLEADING_CONTEXT,
            fake_type="misleading_context",
            is_fake=True,
            split="test",
        ),
    }

    dev_items = score_posts_for_eval([p_dev, p_test], gt, split="dev", config=TriageConfig())
    solo_items = score_posts_for_eval([p_dev], gt, split="dev", config=TriageConfig())
    assert [x.post_id for x in dev_items] == ["dev1"]
    assert dev_items[0].score > solo_items[0].score
    assert dev_items[0].score >= 0.38

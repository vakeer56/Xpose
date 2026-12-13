"""Tests for Phase 8: offline evaluation report (eval/evaluate.py)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from pymongo import AsyncMongoClient

from app import db as appdb
from app.config import Settings
from app.db import Collections
from app.models import (
    AgentLog,
    CampaignAlert,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    ToolWeight,
    Verdict,
    VerdictLabel,
)
from app.verdict import ActiveToolWeights, CalibrationParams
from eval.evaluate import (
    compute_calibration_table,
    compute_group_metrics,
    evaluate_from_records,
    format_report_markdown,
    main as eval_main,
    run_evaluation,
)
from eval.schemas import GROUND_TRUTH_COLLECTION, GroundTruth

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_evaluate"
BASE_TIME = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)


def _make_post(post_id: str, *, triage_score: float = 0.7) -> Post:
    return Post(
        post_id=post_id,
        platform_type=PlatformType.SOCIAL,
        author_handle=f"@user_{post_id}",
        author_followers=120,
        account_age_days=60,
        caption="Sample post caption",
        media_path=f"/tmp/feed/{post_id}.jpg",
        media_type=MediaType.IMAGE,
        engagement_count=10,
        ingested_at=BASE_TIME,
        pipeline_status=PipelineStatus.COMPLETED,
        triage_score=triage_score,
    )


def _make_tool_log(post_id: str, step: int, tool: str, score: float, reliability: float = 0.9) -> AgentLog:
    return AgentLog(
        post_id=post_id,
        step_sequence=step,
        tool_name=tool,
        tool_input={"post_id": post_id},
        tool_output={
            "score": score,
            "finding": f"{tool} score={score:.2f}",
            "reliability": reliability,
            "details": {},
        },
        agent_reasoning="test",
        executed_at=BASE_TIME,
    )


def _build_fixture_records():
    posts = [
        _make_post("p_ai_dev"),
        _make_post("p_manip_test"),
        _make_post("p_mislead_test"),
        _make_post("p_unc_fake"),
        _make_post("p_auth_dev"),
        _make_post("p_auth_test"),
    ]
    gt = {
        "p_ai_dev": GroundTruth(
            post_id="p_ai_dev",
            label=VerdictLabel.AI_GENERATED,
            is_fake=True,
            fake_type="ai_generated",
            campaign_id="camp_1",
            generator="sdxl",
            split="dev",
        ),
        "p_manip_test": GroundTruth(
            post_id="p_manip_test",
            label=VerdictLabel.MANIPULATED,
            is_fake=True,
            fake_type="manipulated",
            campaign_id=None,
            generator="ps_edit",
            split="test",
        ),
        "p_mislead_test": GroundTruth(
            post_id="p_mislead_test",
            label=VerdictLabel.MISLEADING_CONTEXT,
            is_fake=True,
            fake_type="misleading_context",
            campaign_id="camp_1",
            generator=None,
            split="test",
        ),
        "p_unc_fake": GroundTruth(
            post_id="p_unc_fake",
            label=VerdictLabel.AI_GENERATED,
            is_fake=True,
            fake_type="ai_generated",
            campaign_id=None,
            generator="sdxl",
            split="test",
        ),
        "p_auth_dev": GroundTruth(
            post_id="p_auth_dev",
            label=VerdictLabel.AUTHENTIC,
            is_fake=False,
            fake_type=None,
            campaign_id=None,
            generator=None,
            split="dev",
        ),
        "p_auth_test": GroundTruth(
            post_id="p_auth_test",
            label=VerdictLabel.AUTHENTIC,
            is_fake=False,
            fake_type=None,
            campaign_id=None,
            generator=None,
            split="test",
        ),
    }
    logs = [
        _make_tool_log("p_ai_dev", 1, "classifier", 0.92),
        _make_tool_log("p_ai_dev", 2, "metadata", 0.85),
        _make_tool_log("p_manip_test", 1, "classifier", 0.88),
        _make_tool_log("p_manip_test", 2, "metadata", 0.80),
        _make_tool_log("p_mislead_test", 1, "claim_check", 0.90),
        _make_tool_log("p_mislead_test", 2, "provenance", 0.75),
        # Neutral scores -> UNCERTAIN abstention
        _make_tool_log("p_unc_fake", 1, "classifier", 0.50, reliability=0.8),
        _make_tool_log("p_auth_dev", 1, "classifier", 0.10),
        _make_tool_log("p_auth_dev", 2, "metadata", 0.15),
        _make_tool_log("p_auth_test", 1, "classifier", 0.12),
        _make_tool_log("p_auth_test", 2, "metadata", 0.10),
    ]
    verdicts = {
        "p_ai_dev": Verdict(
            post_id="p_ai_dev",
            label=VerdictLabel.AI_GENERATED,
            confidence=0.90,
            priority_score=0.85,
            summary="AI generated",
            fragile=True,
        ),
    }
    alerts = [
        CampaignAlert(
            anchor_post_id="p_ai_dev",
            post_ids=["p_ai_dev", "p_mislead_test"],
            author_handles=["@user_p_ai_dev", "@user_p_mislead_test"],
            platform_types=[PlatformType.SOCIAL],
        ),
        CampaignAlert(
            anchor_post_id="p_auth_dev",
            post_ids=["p_auth_dev", "p_auth_test"],
            author_handles=["@user_p_auth_dev", "@user_p_auth_test"],
            platform_types=[PlatformType.SOCIAL],
        ),
    ]
    tw = ActiveToolWeights(
        weights={"metadata": 1.0, "provenance": 1.0, "classifier": 1.0, "claim_check": 1.0},
        versions={"metadata": 1, "provenance": 1, "classifier": 1, "claim_check": 1},
    )
    cal = CalibrationParams(slope=2.0, intercept=0.0, fitted=False, version="default-unfitted")
    return posts, gt, logs, verdicts, alerts, tw, cal


def test_evaluate_report_sections_markdown_and_json():
    posts, gt, logs, verdicts, alerts, tw, cal = _build_fixture_records()
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        classifier_provider="mock",
        calibration_path=Path("/tmp/calibration_test.json"),
    )
    report = evaluate_from_records(
        posts=posts,
        ground_truth=gt,
        logs=logs,
        verdicts=verdicts,
        alerts=alerts,
        tool_weights=tw,
        calibration=cal,
        settings=settings,
        held_out_generator=None,
    )

    assert report.total_samples == 6
    assert report.fragile_count == 1
    assert report.headline.n_uncertain == 1
    assert report.headline.n_uncertain_fake == 1
    assert report.headline.recall_excl == pytest.approx(1.0)
    assert report.headline.recall_incl == pytest.approx(3 / 4)
    assert report.headline.false_alarm_excl == pytest.approx(0.0)
    assert report.campaign_metrics.planted_campaigns == 1
    assert report.campaign_metrics.detected_alerts == 2
    assert report.campaign_metrics.matched_planted_campaigns == 1
    assert report.campaign_metrics.false_positive_alerts == 1
    assert len(report.calibration_bins) == 5
    assert report.ece is not None and report.brier is not None
    assert len(report.small_sample_warnings) >= 2  # n=6 < 20, n_fake=4 < 5, n_auth=2 < 5

    md = format_report_markdown(report)
    assert "**LLM Provider:** `mock`" in md
    assert "**Classifier Provider:** `mock`" in md
    assert "WARNING (MOCK CLASSIFIER)" in md
    assert "SMALL-SAMPLE WARNING:" in md
    assert "**Pinned Tool Weights:** `v1`" in md
    assert "**Calibration:** `default-unfitted`" in md
    assert "perturbation self-check penalties and campaign evidence are NOT included in headline numbers" in md
    assert "Held-out generator evaluation: not run (no --held-out-generator specified)." in md
    assert "UNCERTAIN (Own Col)" in md
    assert "Precision (Excl. UNCERTAIN)" in md
    assert "Recall (Abst=Miss)" in md
    assert "(n=6)" in md
    assert "## Per-Fake-Type Breakdown" in md
    assert "ai_generated" in md
    assert "manipulated" in md
    assert "misleading_context" in md
    assert "## Dev vs. Test Split Breakdown" in md
    assert "split=dev" in md
    assert "split=test" in md
    assert "## Campaign Detection" in md
    assert "## Confidence Calibration Table" in md
    assert "**ECE:**" in md and "**Brier Score:**" in md

    # JSON serializability check
    payload = json.loads(json.dumps(asdict(report)))
    assert payload["weights_version"] == 1
    assert payload["headline"]["n_total"] == 6


def test_evaluate_no_mock_warning_for_real_classifier_and_held_out_generator():
    posts, gt, logs, verdicts, alerts, tw, cal = _build_fixture_records()
    settings = Settings(
        _env_file=None,
        llm_provider="openai_compatible",
        classifier_provider="huggingface",
    )
    report = evaluate_from_records(
        posts=posts,
        ground_truth=gt,
        logs=logs,
        verdicts=verdicts,
        alerts=alerts,
        tool_weights=tw,
        calibration=cal,
        settings=settings,
        held_out_generator="sdxl",
    )
    md = format_report_markdown(report)
    assert "WARNING (MOCK CLASSIFIER)" not in md
    assert "## Held-Out Generator (sdxl)" in md
    assert report.held_out_generator_metrics is not None
    assert report.held_out_generator_metrics.n_total == 2
    assert "Held-out generator evaluation: not run" not in md


def test_evaluate_missing_held_out_generator_errors_cleanly(capsys):
    posts, gt, logs, verdicts, alerts, tw, cal = _build_fixture_records()
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="not found in ground_truth"):
        evaluate_from_records(
            posts=posts,
            ground_truth=gt,
            logs=logs,
            verdicts=verdicts,
            alerts=alerts,
            tool_weights=tw,
            calibration=cal,
            settings=settings,
            held_out_generator="missing_gen_xyz",
        )

    async def _fake_run(**kwargs):
        return evaluate_from_records(
            posts=posts,
            ground_truth=gt,
            logs=logs,
            verdicts=verdicts,
            alerts=alerts,
            tool_weights=tw,
            calibration=cal,
            settings=settings,
            held_out_generator=kwargs.get("held_out_generator"),
        )

    with patch("eval.evaluate.run_evaluation", side_effect=_fake_run):
        rc = eval_main(["--held-out-generator", "missing_gen_xyz"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "missing_gen_xyz" in err


def test_evaluate_cli_writes_markdown_and_json(tmp_path: Path):
    posts, gt, logs, verdicts, alerts, tw, cal = _build_fixture_records()
    settings = Settings(_env_file=None)
    report = evaluate_from_records(
        posts=posts,
        ground_truth=gt,
        logs=logs,
        verdicts=verdicts,
        alerts=alerts,
        tool_weights=tw,
        calibration=cal,
        settings=settings,
    )
    md_out = tmp_path / "out.md"
    json_out = tmp_path / "out.json"

    async def _fake_run(**_kwargs):
        return report

    with patch("eval.evaluate.run_evaluation", side_effect=_fake_run):
        rc = eval_main(["--output", str(md_out), "--json-output", str(json_out)])

    assert rc == 0
    assert md_out.is_file() and "# Xpose Evaluation Report" in md_out.read_text(encoding="utf-8")
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["total_samples"] == 6
    assert len(data["calibration_bins"]) == 5


def test_pinned_weights_version_ignores_reviewer_overrides(tmp_path: Path):
    """Reviewer overrides + newer tool_weights v2 must not alter a v1-pinned evaluation."""

    async def _run() -> None:
        client = AsyncMongoClient(URI, serverSelectionTimeoutMS=2000, tz_aware=True)
        try:
            await client.admin.command("ping")
        except Exception as exc:
            pytest.skip(f"MongoDB not reachable at {URI}: {exc}")

        await client.drop_database(TEST_DB)
        try:
            db = client[TEST_DB]
            await appdb.ensure_indexes(db)
            await appdb.seed_default_tool_weights(db)

            # Insert v2 weights that heavily suppress classifier
            await db[Collections.TOOL_WEIGHTS].insert_many(
                [
                    ToolWeight(tool="metadata", weight=0.3, version=2, reason="override").model_dump(),
                    ToolWeight(tool="provenance", weight=1.0, version=2, reason="override").model_dump(),
                    ToolWeight(tool="classifier", weight=0.25, version=2, reason="override").model_dump(),
                    ToolWeight(tool="claim_check", weight=1.0, version=2, reason="override").model_dump(),
                ]
            )

            post = _make_post("pin_p1")
            gt = GroundTruth(
                post_id="pin_p1",
                label=VerdictLabel.AI_GENERATED,
                is_fake=True,
                fake_type="ai_generated",
                split="test",
            )
            # Stored verdict was overridden by human reviewer to AUTHENTIC, but logged tool outputs say fake
            overridden_verdict = Verdict(
                post_id="pin_p1",
                label=VerdictLabel.AUTHENTIC,
                confidence=0.99,
                priority_score=0.05,
                summary="Human override",
                human_review_state=HumanReviewState.OVERRIDDEN,
            )
            logs = [_make_tool_log("pin_p1", 1, "classifier", 0.95, reliability=0.95)]

            await db[Collections.POSTS].insert_one(post.model_dump())
            await db[GROUND_TRUTH_COLLECTION].insert_one(gt.model_dump())
            await db[Collections.VERDICTS].insert_one(overridden_verdict.model_dump())
            await db[Collections.AGENT_LOGS].insert_many([l.model_dump() for l in logs])

            cal_file = tmp_path / "cal.json"
            cal_file.write_text(
                json.dumps({"slope": 2.0, "intercept": 0.0, "fitted": False, "version": "pin-test"}),
                encoding="utf-8",
            )
            settings = Settings(_env_file=None, calibration_path=cal_file, tool_weights_version=1)

            report_v1 = await run_evaluation(db=db, settings=settings, weights_version=1)
            assert report_v1.weights_version == 1
            assert report_v1.weights["classifier"] == pytest.approx(1.0)
            # Re-scored from logged tool_results with v1 weights, ignoring human override to AUTHENTIC
            assert report_v1.headline.recall_excl == pytest.approx(1.0)
            assert report_v1.calibration_version == "pin-test"
        finally:
            await client.drop_database(TEST_DB)
            await client.close()

    asyncio.run(_run())

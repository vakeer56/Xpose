"""Tests for Phase 7: reviewer-in-the-loop confirm/override, crash recovery, and tool_weights."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pymongo import AsyncMongoClient

from app import api as api_module
from app import campaign as campaign_engine
from app import db as appdb
from app import main, reviews
from app import verdict as verdict_engine
from app.config import Settings
from app.db import Collections
from app.models import (
    AgentLog,
    Evidence,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    Review,
    ReviewAction,
    ToolResult,
    Verdict,
    VerdictLabel,
)

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_reviews"
BASE_TIME = datetime(2026, 12, 13, 10, 0, 0, tzinfo=timezone.utc)


def _seed_post_and_logs() -> tuple[Post, list[AgentLog], Verdict]:
    post = Post(
        post_id="rev_p1",
        platform_type=PlatformType.SOCIAL,
        author_handle="@suspect_acct",
        author_followers=45,
        account_age_days=5,
        caption="Emergency flood evacuation at central bridge",
        media_type=MediaType.IMAGE,
        media_path="data/feed/rev_p1.jpg",
        engagement_count=900,
        ingested_at=BASE_TIME,
        pipeline_status=PipelineStatus.COMPLETED,
        triage_score=0.78,
    )
    logs = [
        AgentLog(
            post_id="rev_p1",
            step_sequence=1,
            tool_name="metadata",
            tool_input={"tool": "metadata"},
            tool_output={"score": 0.15, "reliability": 0.70, "finding": "Camera EXIF"},
            executed_at=BASE_TIME,
        ),
        AgentLog(
            post_id="rev_p1",
            step_sequence=2,
            tool_name="classifier",
            tool_input={"tool": "classifier"},
            tool_output={"score": 0.88, "reliability": 0.85, "finding": "High synthetic prob"},
            executed_at=BASE_TIME,
        ),
        AgentLog(
            post_id="rev_p1",
            step_sequence=3,
            tool_name="provenance",
            tool_input={"tool": "provenance"},
            tool_output={"score": 0.50, "reliability": 0.15, "finding": "First seen"},
            executed_at=BASE_TIME,
        ),
    ]
    verdict = Verdict(
        verdict_id="rev_v1",
        post_id="rev_p1",
        label=VerdictLabel.AI_GENERATED,
        confidence=0.84,
        priority_score=0.86,
        summary="Flagged by visual classifier.",
        evidence=[Evidence(tool="classifier", finding="High synthetic prob", weight=0.85)],
        counterfactual="Authentic camera provenance would lower this.",
        human_review_state=HumanReviewState.PENDING,
        decided_at=BASE_TIME,
    )
    return post, logs, verdict


@pytest.mark.integration
def test_override_creates_synchronized_weights_version_updates_priority_and_is_used_later(
    monkeypatch,
):
    async def _scenario() -> str:
        mongo = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await mongo.admin.command("ping")
        except Exception:
            await mongo.close()
            return "skip"

        settings = Settings(
            _env_file=None,
            mongo_uri=URI,
            mongo_db=TEST_DB,
            watcher_enabled=False,
            orchestrator_enabled=False,
            self_check_enabled=False,
            campaign_enabled=False,
        )
        tdb = mongo[TEST_DB]
        monkeypatch.setattr(api_module, "get_settings", lambda: settings)
        monkeypatch.setattr(appdb, "get_db", lambda s=None: tdb)

        try:
            await mongo.drop_database(TEST_DB)
            await appdb.ensure_indexes(tdb)
            await appdb.seed_default_tool_weights(tdb)

            post, logs, verdict = _seed_post_and_logs()
            await tdb[Collections.POSTS].insert_one(post.model_dump(mode="json"))
            await tdb[Collections.AGENT_LOGS].insert_many([l.model_dump(mode="json") for l in logs])
            await tdb[Collections.VERDICTS].insert_one(verdict.model_dump(mode="json"))

            test_app = main.create_app(settings)
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # Invalid label rejected with 422
                bad = await client.post(
                    "/api/verdicts/rev_v1/review",
                    json={"action": "override", "new_label": "BOGUS"},
                )
                assert bad.status_code == 422

                # Override AI_GENERATED -> AUTHENTIC
                resp = await client.post(
                    "/api/verdicts/rev_v1/review",
                    json={
                        "action": "override",
                        "new_label": "AUTHENTIC",
                        "note": "Verified original camera file",
                    },
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["idempotent_replay"] is False
                assert body["review"]["original_label"] == "AI_GENERATED"
                assert body["review"]["original_confidence"] == pytest.approx(0.84)
                assert body["review"]["new_label"] == "AUTHENTIC"
                assert body["verdict"]["human_review_state"] == "OVERRIDDEN"
                assert body["verdict"]["label"] == "AUTHENTIC"
                # Priority drops after override to AUTHENTIC
                assert body["verdict"]["priority_score"] < 0.86

                # Synchronized v2 bump across all 4 tools, v1 untouched
                assert body["weights_updated"] is True
                assert body["version_before"] == 1
                assert body["version_after"] == 2
                v1_rows = await tdb[Collections.TOOL_WEIGHTS].find({"version": 1}, {"_id": 0}).to_list(10)
                v2_rows = await tdb[Collections.TOOL_WEIGHTS].find({"version": 2}, {"_id": 0}).to_list(10)
                assert len(v1_rows) == 4
                assert all(r["weight"] == pytest.approx(1.0) for r in v1_rows)
                assert len(v2_rows) == 4
                v2_by_tool = {r["tool"]: r for r in v2_rows}
                # metadata leaned authentic (0.15) -> right -> increased
                assert v2_by_tool["metadata"]["weight"] > 1.0
                # classifier leaned fake (0.88) -> wrong -> decreased
                assert v2_by_tool["classifier"]["weight"] < 1.0
                # provenance was neutral (0.50) -> unchanged
                assert v2_by_tool["provenance"]["weight"] == pytest.approx(1.0)
                # claim_check was not run -> unchanged
                assert v2_by_tool["claim_check"]["weight"] == pytest.approx(1.0)
                assert all(r["reason"].startswith("review:") for r in v2_rows)

                # Double-click / duplicate override is idempotent (no v3, no 2nd Review)
                dup = await client.post(
                    "/api/verdicts/rev_v1/review",
                    json={
                        "action": "override",
                        "new_label": "AUTHENTIC",
                        "note": "Double click",
                    },
                )
                assert dup.status_code == 200
                assert dup.json()["idempotent_replay"] is True
                assert await tdb[Collections.REVIEWS].count_documents({}) == 1
                assert await tdb[Collections.TOOL_WEIGHTS].count_documents({"version": 3}) == 0

                # Conflicting second review returns 409
                conflict = await client.post(
                    "/api/verdicts/rev_v1/review",
                    json={"action": "confirm"},
                )
                assert conflict.status_code == 409

            # Later verdict uses Weights v2 and logs tool_weight_versions=2
            post2 = Post(
                post_id="rev_p2",
                platform_type=PlatformType.SOCIAL,
                author_handle="@next_user",
                author_followers=100,
                account_age_days=30,
                caption="",
                media_type=MediaType.IMAGE,
                pipeline_status=PipelineStatus.INVESTIGATING,
            )
            await tdb[Collections.POSTS].insert_one(post2.model_dump(mode="json"))
            v2_verdict = await verdict_engine.decide_and_save(
                post2,
                {
                    "metadata": ToolResult(score=0.20, finding="Camera EXIF", reliability=0.70),
                    "classifier": ToolResult(score=0.75, finding="Mild AI", reliability=0.70),
                },
                verdict_step_sequence=3,
                db=tdb,
                settings=settings,
            )
            assert v2_verdict.post_id == "rev_p2"
            v2_log = await tdb[Collections.AGENT_LOGS].find_one(
                {"post_id": "rev_p2", "tool_name": "verdict"}, {"_id": 0}
            )
            assert v2_log is not None
            assert v2_log["tool_output"]["tool_weight_versions"]["metadata"] == 2
            assert v2_log["tool_output"]["tool_weight_versions"]["classifier"] == 2

            # Phase 8 prep: pinning tool_weights_version=1 forces v1 even though v2 exists
            pinned_settings = settings.model_copy(update={"tool_weights_version": 1})
            pinned_tw = await verdict_engine.load_active_tool_weights(tdb, settings=pinned_settings)
            assert pinned_tw.versions["metadata"] == 1
            assert pinned_tw.weights["metadata"] == pytest.approx(1.0)

            return "ok"
        finally:
            await mongo.drop_database(TEST_DB)
            await mongo.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")


@pytest.mark.integration
def test_crash_after_verdict_update_recovers_weights_cleanly_on_retry():
    async def _scenario() -> str:
        mongo = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await mongo.admin.command("ping")
        except Exception:
            await mongo.close()
            return "skip"

        settings = Settings(_env_file=None, mongo_uri=URI, mongo_db=TEST_DB)
        tdb = mongo[TEST_DB]
        try:
            await mongo.drop_database(TEST_DB)
            await appdb.ensure_indexes(tdb)
            await appdb.seed_default_tool_weights(tdb)

            post, logs, verdict = _seed_post_and_logs()
            await tdb[Collections.POSTS].insert_one(post.model_dump(mode="json"))
            await tdb[Collections.AGENT_LOGS].insert_many([l.model_dump(mode="json") for l in logs])
            await tdb[Collections.VERDICTS].insert_one(verdict.model_dump(mode="json"))

            async def _simulate_crash():
                raise RuntimeError("Simulated process crash after verdict update")

            with pytest.raises(RuntimeError, match="Simulated process crash"):
                await reviews.submit_review(
                    "rev_v1",
                    action=ReviewAction.OVERRIDE,
                    new_label=VerdictLabel.AUTHENTIC,
                    note="Crash test",
                    db=tdb,
                    settings=settings,
                    before_weights_hook=_simulate_crash,
                )

            # Mid-crash state: Review + Verdict updated, but v2 weights NOT written yet
            mid_verdict = await tdb[Collections.VERDICTS].find_one({"verdict_id": "rev_v1"}, {"_id": 0})
            assert mid_verdict is not None
            assert mid_verdict["human_review_state"] == HumanReviewState.OVERRIDDEN.value
            assert await tdb[Collections.TOOL_WEIGHTS].count_documents({"version": 2}) == 0

            # Retry same review -> finishes missing weights step without duplicating Review!
            recovered = await reviews.submit_review(
                "rev_v1",
                action=ReviewAction.OVERRIDE,
                new_label=VerdictLabel.AUTHENTIC,
                note="Crash test",
                db=tdb,
                settings=settings,
            )
            assert recovered.weights_updated is True
            assert recovered.version_after == 2
            assert await tdb[Collections.REVIEWS].count_documents({}) == 1
            assert await tdb[Collections.TOOL_WEIGHTS].count_documents({"version": 2}) == 4

            return "ok"
        finally:
            await mongo.drop_database(TEST_DB)
            await mongo.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")


@pytest.mark.integration
def test_uncertain_override_writes_no_new_version_and_reviewed_verdicts_immune_to_reprocessing():
    async def _scenario() -> str:
        mongo = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await mongo.admin.command("ping")
        except Exception:
            await mongo.close()
            return "skip"

        settings = Settings(
            _env_file=None,
            mongo_uri=URI,
            mongo_db=TEST_DB,
            self_check_enabled=False,
            campaign_enabled=False,
        )
        tdb = mongo[TEST_DB]
        try:
            await mongo.drop_database(TEST_DB)
            await appdb.ensure_indexes(tdb)
            await appdb.seed_default_tool_weights(tdb)

            post, logs, verdict = _seed_post_and_logs()
            await tdb[Collections.POSTS].insert_one(post.model_dump(mode="json"))
            await tdb[Collections.AGENT_LOGS].insert_many([l.model_dump(mode="json") for l in logs])
            await tdb[Collections.VERDICTS].insert_one(verdict.model_dump(mode="json"))

            # Override to UNCERTAIN writes no new tool_weights version
            res = await reviews.submit_review(
                "rev_v1",
                action=ReviewAction.OVERRIDE,
                new_label=VerdictLabel.UNCERTAIN,
                note="Needs more context",
                db=tdb,
                settings=settings,
            )
            assert res.weights_updated is False
            assert res.version_before == 1 and res.version_after == 1
            assert await tdb[Collections.TOOL_WEIGHTS].count_documents({"version": 2}) == 0

            # Automated reprocessing must NEVER overwrite an OVERRIDDEN or CONFIRMED verdict
            after_reprocess = await verdict_engine.decide_and_save(
                post,
                {
                    "classifier": ToolResult(score=0.95, finding="Strong AI", reliability=0.90),
                },
                db=tdb,
                settings=settings,
            )
            assert after_reprocess.label is VerdictLabel.UNCERTAIN
            assert after_reprocess.human_review_state is HumanReviewState.OVERRIDDEN

            # Campaign evaluation also leaves OVERRIDDEN/CONFIRMED verdicts untouched
            await campaign_engine.evaluate_and_apply_campaign(
                post,
                after_reprocess,
                current_tool_results={},
                db=tdb,
                settings=settings.model_copy(update={"campaign_enabled": True}),
            )
            stored = await tdb[Collections.VERDICTS].find_one({"verdict_id": "rev_v1"}, {"_id": 0})
            assert stored is not None
            assert stored["label"] == VerdictLabel.UNCERTAIN.value
            assert stored["human_review_state"] == HumanReviewState.OVERRIDDEN.value

            return "ok"
        finally:
            await mongo.drop_database(TEST_DB)
            await mongo.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")

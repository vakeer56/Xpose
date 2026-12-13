"""Tests for Phase 6 REST endpoints, CORS policy, path/claim sanitization, and SSE live stream."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError
from pymongo import AsyncMongoClient

from app import api as api_module
from app import db as appdb
from app import main
from app.config import Settings
from app.db import Collections
from app.models import (
    AgentLog,
    CampaignAlert,
    Evidence,
    HumanReviewState,
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    ProvenanceEdge,
    ProvenanceRelation,
    SelfCheckInfo,
    VariantCheck,
    Verdict,
    VerdictLabel,
)

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_api"
BASE_TIME = datetime(2026, 12, 13, 8, 0, 0, tzinfo=timezone.utc)


def _write_png(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="PNG")
    return path


def _parse_sse_frames(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((event_type, json.loads("\n".join(data_lines))))
    return frames


def test_cors_rejects_wildcard_and_allows_only_configured_vite_origins(monkeypatch):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cors_origins=["*"])

    async def _fake_ping() -> bool:
        return True

    monkeypatch.setattr(appdb, "ping", _fake_ping)

    settings = Settings(
        _env_file=None,
        cors_origins=["http://localhost:5173"],
        watcher_enabled=False,
        orchestrator_enabled=False,
    )
    test_app = main.create_app(settings)

    async def _run():
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            allowed = await client.get(
                "/health",
                headers={"Origin": "http://localhost:5173"},
            )
            assert allowed.status_code == 200
            assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

            blocked = await client.get(
                "/health",
                headers={"Origin": "https://evil.example"},
            )
            assert blocked.status_code == 200
            assert "access-control-allow-origin" not in blocked.headers

            preflight_post_localhost = await client.options(
                "/api/verdicts/v1/review",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert preflight_post_localhost.status_code == 200
            assert (
                preflight_post_localhost.headers.get("access-control-allow-origin")
                == "http://localhost:5173"
            )

            preflight_post_evil = await client.options(
                "/api/verdicts/v1/review",
                headers={
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert preflight_post_evil.status_code == 400

            preflight_delete = await client.options(
                "/api/verdicts/v1/review",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "DELETE",
                },
            )
            assert preflight_delete.status_code == 400

    asyncio.run(_run())


@pytest.mark.integration
def test_rest_endpoints_sanitization_media_guard_queue_ranking_and_read_only(
    tmp_path: Path, monkeypatch
):
    async def _scenario() -> str:
        mongo = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await mongo.admin.command("ping")
        except Exception:
            await mongo.close()
            return "skip"

        data_dir = tmp_path / "data"
        feed_dir = data_dir / "feed"
        valid_img = _write_png(feed_dir / "p_ai.png", (210, 50, 60))
        valid_img_2 = _write_png(feed_dir / "p_manip.png", (200, 140, 40))
        outside_img = _write_png(tmp_path / "outside_secret.png", (10, 10, 10))

        settings = Settings(
            _env_file=None,
            mongo_uri=URI,
            mongo_db=TEST_DB,
            data_dir=data_dir,
            watcher_enabled=False,
            orchestrator_enabled=False,
            sse_poll_interval_s=0.06,
        )
        tdb = mongo[TEST_DB]
        monkeypatch.setattr(api_module, "get_settings", lambda: settings)
        monkeypatch.setattr(appdb, "get_db", lambda s=None: tdb)

        try:
            await mongo.drop_database(TEST_DB)
            await appdb.ensure_indexes(tdb)

            # Plant a ground_truth collection in MongoDB to verify API never queries or leaks it
            await tdb["ground_truth"].insert_many(
                [
                    {
                        "post_id": "p_unjudged",
                        "is_fake": True,
                        "fake_type": "ai_generated",
                        "campaign_id": "secret_camp_99",
                    },
                    {
                        "post_id": "p_ai",
                        "is_fake": True,
                        "fake_type": "ai_generated",
                        "campaign_id": "secret_camp_99",
                    },
                ]
            )

            posts = [
                Post(
                    post_id="p_ai",
                    platform_type=PlatformType.SOCIAL,
                    author_handle="@bot_alpha",
                    author_followers=12,
                    account_age_days=2,
                    caption="Emergency dam burst flood footage",
                    media_path=str(valid_img),
                    media_type=MediaType.IMAGE,
                    engagement_count=1200,
                    ingested_at=BASE_TIME,
                    pipeline_status=PipelineStatus.COMPLETED,
                    triage_score=0.81,
                ),
                Post(
                    post_id="p_manip",
                    platform_type=PlatformType.MESSAGING,
                    author_handle="@editor_beta",
                    author_followers=95,
                    account_age_days=40,
                    caption="Edited composite street scene",
                    media_path=str(valid_img_2),
                    media_type=MediaType.IMAGE,
                    engagement_count=340,
                    ingested_at=BASE_TIME + timedelta(seconds=5),
                    pipeline_status=PipelineStatus.COMPLETED,
                    triage_score=0.64,
                ),
                Post(
                    post_id="p_uncertain",
                    platform_type=PlatformType.SOCIAL,
                    author_handle="@ambiguous_user",
                    author_followers=300,
                    account_age_days=120,
                    caption="Blurry nighttime clip",
                    media_path=None,
                    media_type=MediaType.TEXT,
                    engagement_count=90,
                    ingested_at=BASE_TIME + timedelta(seconds=10),
                    pipeline_status=PipelineStatus.COMPLETED,
                    triage_score=0.45,
                ),
                Post(
                    post_id="p_auth",
                    platform_type=PlatformType.VIDEO,
                    author_handle="@verified_reporter",
                    author_followers=15000,
                    account_age_days=900,
                    caption="Morning commute update",
                    media_path=str(outside_img),  # Intentionally outside data/feed/ to test 404 guard
                    media_type=MediaType.IMAGE,
                    engagement_count=500,
                    ingested_at=BASE_TIME + timedelta(seconds=15),
                    pipeline_status=PipelineStatus.COMPLETED,
                    triage_score=0.41,
                ),
                Post(
                    post_id="p_unjudged",
                    platform_type=PlatformType.SOCIAL,
                    author_handle="@pending_acct",
                    author_followers=25,
                    account_age_days=4,
                    caption="Still under investigation",
                    media_path=str(valid_img),
                    media_type=MediaType.IMAGE,
                    engagement_count=50,
                    ingested_at=BASE_TIME + timedelta(seconds=20),
                    pipeline_status=PipelineStatus.INVESTIGATING,
                    triage_score=0.58,
                ),
            ]
            await tdb[Collections.POSTS].insert_many([p.model_dump(mode="json") for p in posts])

            # Logs: include a raw __claim__ row AND a finalized step-1 row carrying internal lease
            # metadata + a leaked absolute path in details to prove deep sanitization.
            logs = [
                AgentLog(
                    log_id="log_triage_ai",
                    post_id="p_ai",
                    step_sequence=0,
                    tool_name="triage",
                    tool_input={"platform_type": "social"},
                    tool_output={"score": 0.81},
                    agent_reasoning="High urgency + young account.",
                    executed_at=BASE_TIME,
                ),
                AgentLog(
                    log_id="log_step1_ai",
                    post_id="p_ai",
                    step_sequence=1,
                    tool_name="metadata",
                    tool_input={
                        "tool": "metadata",
                        "has_media_path": True,
                        "media_path": str(valid_img),
                        "claim_token": "secret_lease_token_123",
                        "claimed_at": "2026-12-13T08:00:01.000000Z",
                        "claim_state": "completed",
                        "recovered_stale_claim": True,
                    },
                    tool_output={
                        "score": 0.92,
                        "reliability": 0.90,
                        "finding": f"Synthetic marker detected in {valid_img} (/tmp/leak/file.png)",
                    },
                    agent_reasoning=f"Inspected header at {outside_img}",
                    executed_at=BASE_TIME + timedelta(seconds=1),
                ),
                AgentLog(
                    log_id="log_claim_lock",
                    post_id="p_unjudged",
                    step_sequence=1,
                    tool_name="__claim__",
                    tool_input={
                        "claiming": True,
                        "claim_token": "active_lock_999",
                        "claim_state": "in_progress",
                    },
                    tool_output={"claimed": True},
                    agent_reasoning="Claimed INVESTIGATING post for orchestrator execution.",
                    executed_at=BASE_TIME + timedelta(seconds=21),
                ),
            ]
            await tdb[Collections.AGENT_LOGS].insert_many([l.model_dump(mode="json") for l in logs])

            verdicts = [
                Verdict(
                    verdict_id="v_auth",
                    post_id="p_auth",
                    label=VerdictLabel.AUTHENTIC,
                    confidence=0.89,
                    priority_score=0.72,  # Intentionally high to prove non-authentic tier ranks ahead
                    summary="Consistent camera provenance and clean visual statistics.",
                    evidence=[Evidence(tool="metadata", finding="Consistent camera EXIF", weight=0.7)],
                    counterfactual="Editing traces or claim contradiction would alter this verdict.",
                    decided_at=BASE_TIME + timedelta(seconds=16),
                ),
                Verdict(
                    verdict_id="v_uncertain",
                    post_id="p_uncertain",
                    label=VerdictLabel.UNCERTAIN,
                    confidence=0.51,
                    priority_score=0.55,
                    abstained=True,
                    summary="Insufficient directional forensic signal; abstaining.",
                    evidence=[],
                    counterfactual="Corroborating visual or trusted-fact evidence would resolve this.",
                    decided_at=BASE_TIME + timedelta(seconds=12),
                ),
                Verdict(
                    verdict_id="v_manip",
                    post_id="p_manip",
                    label=VerdictLabel.MANIPULATED,
                    confidence=0.63,
                    priority_score=0.66,
                    fragile=True,
                    self_check=SelfCheckInfo(
                        ran_perturbation_test=True,
                        baseline_label=VerdictLabel.MANIPULATED,
                        baseline_classifier_score=0.79,
                        variants=[
                            VariantCheck(
                                variant="jpeg_q65",
                                classifier_score=0.31,
                                resulting_label=VerdictLabel.UNCERTAIN,
                                flipped=True,
                            )
                        ],
                        flipped_variants=["jpeg_q65"],
                        confidence_penalty=0.15,
                        notes=["jpeg_q65 flipped baseline label"],
                    ),
                    summary="Composite edit detected on real capture; sensitive to JPEG recompression.",
                    evidence=[Evidence(tool="metadata", finding="Composite AI edit marker", weight=0.65)],
                    counterfactual="Unedited original camera file with matching hash would lower this.",
                    human_review_state=HumanReviewState.PENDING,
                    decided_at=BASE_TIME + timedelta(seconds=7),
                ),
                Verdict(
                    verdict_id="v_ai",
                    post_id="p_ai",
                    label=VerdictLabel.AI_GENERATED,
                    confidence=0.93,
                    priority_score=0.91,
                    summary="Synthetic AI generation markers corroborated by visual classifier.",
                    evidence=[
                        Evidence(tool="metadata", finding="trainedAlgorithmicMedia tag", weight=0.90),
                        Evidence(tool="classifier", finding="High synthetic probability", weight=0.80),
                    ],
                    counterfactual="Authentic camera capture provenance would lower this score.",
                    decided_at=BASE_TIME + timedelta(seconds=3),
                ),
            ]
            await tdb[Collections.VERDICTS].insert_many([v.model_dump(mode="json") for v in verdicts])

            await tdb[Collections.PROVENANCE_EDGES].insert_one(
                ProvenanceEdge(
                    source_post="p_ai",
                    target_post="p_unjudged",
                    hash_distance=0,
                    relation=ProvenanceRelation.DUPLICATE,
                    first_seen=BASE_TIME + timedelta(seconds=20),
                ).model_dump(mode="json")
            )

            await tdb[Collections.CAMPAIGNS].insert_many(
                [
                    CampaignAlert(
                        cluster_id="camp_low",
                        anchor_post_id="p_auth",
                        post_ids=["p_auth"],
                        author_handles=["@verified_reporter"],
                        platform_types=[PlatformType.VIDEO],
                        young_account_count=0,
                        verdict_labels={"p_auth": VerdictLabel.AUTHENTIC},
                        severity="low",
                        coordination_reason="authentic_reshare",
                        first_seen=BASE_TIME,
                        last_seen=BASE_TIME + timedelta(seconds=5),
                        updated_at=BASE_TIME + timedelta(seconds=5),
                    ).model_dump(mode="json"),
                    CampaignAlert(
                        cluster_id="camp_high",
                        anchor_post_id="p_ai",
                        post_ids=["p_ai", "p_unjudged"],
                        author_handles=["@bot_alpha", "@pending_acct"],
                        platform_types=[PlatformType.SOCIAL],
                        young_account_count=2,
                        median_gap_s=1.0,
                        verdict_labels={"p_ai": VerdictLabel.AI_GENERATED},
                        severity="high",
                        coordination_reason="young_accounts_and_burst",
                        first_seen=BASE_TIME,
                        last_seen=BASE_TIME + timedelta(seconds=20),
                        updated_at=BASE_TIME + timedelta(seconds=20),
                    ).model_dump(mode="json"),
                ]
            )

            test_app = main.create_app(settings)
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Stats
                r_stats = await client.get("/api/stats")
                assert r_stats.status_code == 200
                stats = r_stats.json()
                assert stats["total_posts"] == 5
                assert stats["flagged_count"] == 2
                assert stats["uncertain_count"] == 1
                assert stats["authentic_count"] == 1
                assert stats["fragile_count"] == 1
                assert stats["active_campaigns"] == 2

                # 2. Sanitization across all JSON endpoints
                endpoints = [
                    "/api/posts",
                    "/api/posts/p_ai",
                    "/api/posts/p_unjudged",
                    "/api/logs",
                    "/api/logs?post_id=p_ai",
                    "/api/queue",
                    "/api/verdicts/p_manip",
                    "/api/campaigns",
                    "/api/provenance",
                ]
                forbidden_substrings = [
                    "media_path",
                    str(tmp_path),
                    "/tmp/leak",
                    "/home/",
                    "__claim__",
                    "claim_token",
                    "claim_state",
                    "claimed_at",
                    "recovered_stale_claim",
                    "secret_lease_token_123",
                    "active_lock_999",
                    "is_fake",
                    "fake_type",
                    "campaign_id",
                    "secret_camp_99",
                ]
                for ep in endpoints:
                    resp = await client.get(ep)
                    assert resp.status_code == 200, ep
                    body_text = resp.text
                    for token in forbidden_substrings:
                        assert token not in body_text, f"Leaked {token!r} in {ep}: {body_text}"

                # 3. Media endpoint: serves inside data/feed/, rejects outside path and text post
                ok_media = await client.get("/api/media/p_ai")
                assert ok_media.status_code == 200
                assert ok_media.headers["content-type"].startswith("image/png")
                assert ok_media.content.startswith(b"\x89PNG")

                blocked_outside = await client.get("/api/media/p_auth")
                assert blocked_outside.status_code == 404

                text_media = await client.get("/api/media/p_uncertain")
                assert text_media.status_code == 404

                missing_media = await client.get("/api/media/nonexistent")
                assert missing_media.status_code == 404

                # 4. Queue ranking: non-authentic first by priority_score desc -> UNCERTAIN -> AUTHENTIC
                queue_items = (await client.get("/api/queue")).json()
                assert [item["post_id"] for item in queue_items] == [
                    "p_ai",
                    "p_manip",
                    "p_uncertain",
                    "p_auth",
                ]
                assert queue_items[1]["fragile"] is True
                assert queue_items[1]["self_check"]["flipped_variants"] == ["jpeg_q65"]
                assert queue_items[1]["human_review_state"] == "PENDING"
                assert queue_items[0]["post"]["media_url"] == "/api/media/p_ai"

                # 5. Campaigns ordered high -> low
                camp_items = (await client.get("/api/campaigns")).json()
                assert [c["cluster_id"] for c in camp_items] == ["camp_high", "camp_low"]

                # 6. Provenance node colors/labels come ONLY from verdicts (p_unjudged has ground_truth
                #    ai_generated in Mongo, yet verdict_label MUST be None!)
                prov = (await client.get("/api/provenance")).json()
                nodes_by_id = {n["post_id"]: n for n in prov["nodes"]}
                assert nodes_by_id["p_ai"]["verdict_label"] == "AI_GENERATED"
                assert nodes_by_id["p_unjudged"]["verdict_label"] is None

                # 7. Unrelated mutation paths remain 404/405; tool-weights GET works
                for mut_path in ("/api/reviews", "/api/queue/p_ai"):
                    mut_resp = await client.post(mut_path, json={"action": "confirm"})
                    assert mut_resp.status_code in (404, 405)

                tw_resp = await client.get("/api/tool-weights")
                assert tw_resp.status_code == 200
                assert tw_resp.json()["active_version"] == 1

            return "ok"
        finally:
            await mongo.drop_database(TEST_DB)
            await mongo.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")


@pytest.mark.integration
def test_sse_stream_suppresses_claims_matches_snapshot_shapes_and_handles_live_diff(
    tmp_path: Path, monkeypatch
):
    async def _scenario() -> str:
        mongo = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
        try:
            await mongo.admin.command("ping")
        except Exception:
            await mongo.close()
            return "skip"

        data_dir = tmp_path / "data"
        img_file = _write_png(data_dir / "feed" / "sse_p1.png")
        settings = Settings(
            _env_file=None,
            mongo_uri=URI,
            mongo_db=TEST_DB,
            data_dir=data_dir,
            watcher_enabled=False,
            orchestrator_enabled=False,
            sse_poll_interval_s=0.06,
        )
        tdb = mongo[TEST_DB]
        monkeypatch.setattr(api_module, "get_settings", lambda: settings)
        monkeypatch.setattr(appdb, "get_db", lambda s=None: tdb)

        try:
            await mongo.drop_database(TEST_DB)
            await appdb.ensure_indexes(tdb)

            await tdb[Collections.POSTS].insert_one(
                Post(
                    post_id="sse_p1",
                    platform_type=PlatformType.SOCIAL,
                    author_handle="@stream_acct",
                    author_followers=50,
                    account_age_days=5,
                    caption="Initial post",
                    media_path=str(img_file),
                    media_type=MediaType.IMAGE,
                    ingested_at=BASE_TIME,
                    pipeline_status=PipelineStatus.INVESTIGATING,
                ).model_dump(mode="json")
            )
            # __claim__ placeholder MUST NEVER be emitted on SSE
            await tdb[Collections.AGENT_LOGS].insert_one(
                AgentLog(
                    post_id="sse_p1",
                    step_sequence=1,
                    tool_name="__claim__",
                    tool_input={"claiming": True, "claim_token": "tok_sse", "claim_state": "in_progress"},
                    tool_output={"claimed": True},
                    executed_at=BASE_TIME,
                ).model_dump(mode="json")
            )

            test_app = main.create_app(settings)
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # A) Replay stream emits post (matching PublicPost), suppresses __claim__, zero path leaks
                replay_resp = await client.get("/api/stream?replay=true&max_polls=1")
                assert replay_resp.status_code == 200
                assert replay_resp.headers["content-type"].startswith("text/event-stream")
                assert "__claim__" not in replay_resp.text
                assert "media_path" not in replay_resp.text
                assert str(tmp_path) not in replay_resp.text

                frames = _parse_sse_frames(replay_resp.text)
                post_events = [payload for ev, payload in frames if ev == "post"]
                log_events = [payload for ev, payload in frames if ev == "agent_log"]
                assert len(post_events) == 1
                assert log_events == []
                validated_post = api_module.PublicPost.model_validate(post_events[0])
                assert validated_post.post_id == "sse_p1"
                assert validated_post.media_url == "/api/media/sse_p1"

                # B) Live incremental stream (replay=false): ignores baseline post, then emits
                #    updated post + finalized step-1 log + verdict when orchestrator finishes!
                async def _writer():
                    await asyncio.sleep(0.03)
                    await tdb[Collections.AGENT_LOGS].update_one(
                        {"post_id": "sse_p1", "step_sequence": 1},
                        {
                            "$set": {
                                "tool_name": "metadata",
                                "tool_input": {
                                    "tool": "metadata",
                                    "claim_token": "tok_sse",
                                    "claim_state": "completed",
                                },
                                "tool_output": {"score": 0.92, "reliability": 0.90},
                                "agent_reasoning": "Synthetic marker found.",
                            }
                        },
                    )
                    await tdb[Collections.VERDICTS].insert_one(
                        Verdict(
                            verdict_id="v_sse_1",
                            post_id="sse_p1",
                            label=VerdictLabel.AI_GENERATED,
                            confidence=0.90,
                            priority_score=0.82,
                            summary="AI generated image.",
                            evidence=[Evidence(tool="metadata", finding="AI tag", weight=0.9)],
                            counterfactual="Camera EXIF would lower this.",
                            decided_at=BASE_TIME + timedelta(seconds=2),
                        ).model_dump(mode="json")
                    )
                    await tdb[Collections.POSTS].update_one(
                        {"post_id": "sse_p1"},
                        {"$set": {"pipeline_status": PipelineStatus.COMPLETED.value}},
                    )

                writer_task = asyncio.create_task(_writer())
                live_resp = await client.get("/api/stream?replay=false&max_polls=2")
                await writer_task

                assert "__claim__" not in live_resp.text
                assert "claim_token" not in live_resp.text
                live_frames = _parse_sse_frames(live_resp.text)
                by_type: dict[str, list[dict[str, Any]]] = {}
                for ev, payload in live_frames:
                    by_type.setdefault(ev, []).append(payload)

                assert by_type["heartbeat"][0]["status"] == "connected"
                # Every streamed payload validates against the exact REST snapshot DTO schema
                streamed_post = api_module.PublicPost.model_validate(by_type["post"][0])
                assert streamed_post.pipeline_status is PipelineStatus.COMPLETED
                assert streamed_post.verdict_summary is not None
                assert streamed_post.verdict_summary.label is VerdictLabel.AI_GENERATED

                streamed_log = api_module.PublicAgentLog.model_validate(by_type["agent_log"][0])
                assert streamed_log.tool_name == "metadata"
                assert "claim_token" not in streamed_log.tool_input

                streamed_verdict = api_module.PublicVerdict.model_validate(by_type["verdict"][0])
                assert streamed_verdict.post_id == "sse_p1"
                assert streamed_verdict.post is not None
                assert streamed_verdict.post.media_url == "/api/media/sse_p1"

            return "ok"
        finally:
            await mongo.drop_database(TEST_DB)
            await mongo.close()

    if asyncio.run(_scenario()) == "skip":
        pytest.skip("MongoDB not reachable")


def test_sse_emits_degraded_heartbeat_when_db_unavailable(monkeypatch):
    class _BrokenDB:
        def __getitem__(self, name: str):
            raise RuntimeError("MongoDB connection refused")

    settings = Settings(
        _env_file=None,
        watcher_enabled=False,
        orchestrator_enabled=False,
        sse_poll_interval_s=0.06,
    )
    monkeypatch.setattr(api_module, "get_settings", lambda: settings)
    monkeypatch.setattr(appdb, "get_db", lambda s=None: _BrokenDB())

    test_app = main.create_app(settings)

    async def _run():
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/stream?replay=false&max_polls=1")
            assert resp.status_code == 200
            frames = _parse_sse_frames(resp.text)
            assert any(
                ev == "heartbeat" and payload.get("db") == "unavailable"
                for ev, payload in frames
            )

    asyncio.run(_run())

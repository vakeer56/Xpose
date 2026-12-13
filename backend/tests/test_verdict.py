from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from pymongo import AsyncMongoClient

from app import db as appdb
from app import orchestrator
from app.config import REPO_ROOT, Settings
from app.db import Collections
from app.models import (
    MediaType,
    PipelineStatus,
    PlatformType,
    Post,
    ToolResult,
    ToolWeight,
    VerdictLabel,
)
from app.tools import classifier, metadata
from app.verdict import (
    ActiveToolWeights,
    CalibratedConfidenceEstimator,
    CalibrationParams,
    decide_and_save,
    decide_verdict,
    load_calibration,
)
from eval.fit_calibration import write_calibration_file

URI = "mongodb://localhost:27017"
TEST_DB = "xpose_test_verdict"
BASE_TIME = datetime(2026, 12, 12, 14, 0, 0, tzinfo=timezone.utc)
DEFAULT_FACTS = REPO_ROOT / "data" / "trusted_facts.json"


def run(coro):
    return asyncio.run(coro)


def make_post(**kw) -> Post:
    defaults = dict(
        post_id="p_verdict",
        platform_type=PlatformType.SOCIAL,
        author_handle="@poster",
        author_followers=400,
        account_age_days=250,
        caption="",
        media_path="/tmp/sample.jpg",
        media_type=MediaType.IMAGE,
        engagement_count=30,
        triage_score=0.48,
        pipeline_status=PipelineStatus.INVESTIGATING,
        ingested_at=BASE_TIME,
    )
    defaults.update(kw)
    return Post(**defaults)


def _write_apple_cleanup_noisy_jpeg(path: Path) -> Path:
    """Reproduces my_photo.jpg's XMP + camera EXIF on natural sensor-grain pixels."""
    rng = np.random.default_rng(77)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    base = np.stack(
        [
            95.0 + 35.0 * np.sin(xx / 12.0),
            115.0 + 30.0 * np.cos(yy / 10.0),
            140.0 + 25.0 * np.sin((xx + yy) / 14.0),
        ],
        axis=-1,
    )
    noisy = np.clip(base + rng.normal(0.0, 14.0, size=base.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy, mode="RGB")

    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Apple"
    exif[ExifTags.Base.Model] = "iPhone 16 Plus"
    exif[ExifTags.Base.Software] = "27.0"
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    ifd[36867] = "2026:09:06 14:57:01"
    ifd[33437] = (16, 10)
    ifd[42080] = 2  # CompositeImage = 2

    xmp = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 6.0.0">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:exif="http://ns.adobe.com/exif/1.0/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'exif:CompositeImage="2" '
        'photoshop:DateCreated="2026-09-06T14:57:01" '
        'photoshop:Credit="Apple Photos Clean Up" '
        'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia" '
        'xmp:CreatorTool="27.0"/>'
        "</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    ).encode("utf-8")

    img.save(path, format="JPEG", exif=exif.tobytes(), xmp=xmp)
    return path


# ---------------------------------------------------------------- all 5 labels + contract
def test_all_five_verdict_labels_and_explicit_confidence_definition():
    settings = Settings(_env_file=None, calibration_path= Path("/tmp/nonexistent_cal.json"))

    # 1. AUTHENTIC: confidence = 1 - P(non-authentic)
    v_auth, a_auth = decide_verdict(
        make_post(),
        {
            "metadata": ToolResult(
                score=0.15,
                finding="Consistent Canon camera EXIF.",
                reliability=0.70,
                details={"camera_exif_present": True, "marker_type": "camera_exif"},
            ),
            "classifier": ToolResult(
                score=0.14,
                finding="Natural sensor noise.",
                reliability=0.65,
            ),
        },
        settings=settings,
    )
    assert v_auth.label is VerdictLabel.AUTHENTIC
    assert v_auth.abstained is False
    assert v_auth.confidence == pytest.approx(round(1.0 - a_auth.p_non_authentic, 4))
    assert v_auth.confidence > 0.80
    assert v_auth.priority_score <= 0.15

    # 2. AI_GENERATED: confidence = P(non-authentic)
    v_ai, a_ai = decide_verdict(
        make_post(),
        {
            "metadata": ToolResult(
                score=0.92,
                finding="Embedded Stable Diffusion generation chunk.",
                reliability=0.90,
                details={"camera_exif_present": False, "marker_type": "synthetic_ai"},
            ),
            "provenance": ToolResult(
                score=0.50,
                finding="First seen.",
                reliability=0.15,
                details={"first_seen": True},
            ),
        },
        skipped_tools={"classifier": "uncontested_synthetic_ai_metadata", "claim_check": "empty_caption"},
        settings=settings,
    )
    assert v_ai.label is VerdictLabel.AI_GENERATED
    assert v_ai.abstained is False
    assert v_ai.confidence == pytest.approx(a_ai.p_non_authentic)
    assert v_ai.confidence > 0.78
    # Skipped tools are treated as "not run" (excluded from evidence list)
    assert {e.tool for e in v_ai.evidence} == {"metadata", "provenance"}

    # 3. MANIPULATED (via perceptual edited_copy)
    v_manip, a_manip = decide_verdict(
        make_post(),
        {
            "metadata": ToolResult(score=0.50, finding="Stripped EXIF.", reliability=0.15),
            "provenance": ToolResult(
                score=0.80,
                finding="Perceptually altered copy of earlier post (dHash=5/64).",
                reliability=0.78,
                details={"edited_copy_count": 1},
            ),
        },
        settings=settings,
    )
    assert v_manip.label is VerdictLabel.MANIPULATED
    assert v_manip.abstained is False
    assert v_manip.confidence == pytest.approx(a_manip.p_non_authentic)

    # 4. MISLEADING_CONTEXT: genuine camera EXIF + contradicted caption claim
    v_mis, a_mis = decide_verdict(
        make_post(caption="BREAKING: severe flood today in the capital!"),
        {
            "metadata": ToolResult(
                score=0.15,
                finding="Consistent camera EXIF.",
                reliability=0.70,
                details={"camera_exif_present": True, "marker_type": "camera_exif"},
            ),
            "claim_check": ToolResult(
                score=0.88,
                finding="Contradicts FACT-CAPITAL-FLOOD-2019.",
                reliability=0.85,
                details={"match_status": "contradicts"},
            ),
        },
        settings=settings,
    )
    assert v_mis.label is VerdictLabel.MISLEADING_CONTEXT
    assert v_mis.abstained is False
    assert v_mis.confidence == pytest.approx(a_mis.p_non_authentic)
    assert v_mis.confidence > 0.75

    # 5. UNCERTAIN (abstention on stripped-EXIF + first-seen neutral signals)
    v_unc, _ = decide_verdict(
        make_post(),
        {
            "metadata": ToolResult(score=0.50, finding="No EXIF.", reliability=0.15),
            "provenance": ToolResult(score=0.50, finding="First seen.", reliability=0.15),
        },
        settings=settings,
    )
    assert v_unc.label is VerdictLabel.UNCERTAIN
    assert v_unc.abstained is True
    assert v_unc.counterfactual

    contract = v_ai.to_contract().model_dump(mode="json")
    assert set(contract) == {
        "post_id",
        "label",
        "confidence",
        "priority",
        "summary",
        "evidence",
        "abstained",
        "fragile",
        "self_check",
        "counterfactual",
    }


def test_apple_photos_clean_up_composite_fixture_becomes_manipulated_not_ai_generated(tmp_path):
    """Real camera capture with compositeWithTrainedAlgorithmicMedia + natural pixels -> MANIPULATED."""
    settings = Settings(_env_file=None, calibration_path=tmp_path / "missing_cal.json")
    cleanup_path = _write_apple_cleanup_noisy_jpeg(tmp_path / "cleanup_capture.jpg")
    post = make_post(media_path=str(cleanup_path))

    meta_res = run(metadata.run(post, settings=settings))
    clf_res = run(classifier.run(post, settings=settings))
    # Classifier sees natural sensor grain (< 0.30), while metadata reports ai_composite_edit + camera_exif
    assert clf_res.score < 0.30
    assert meta_res.details["camera_exif_present"] is True
    assert meta_res.details["marker_type"] == "ai_composite_edit"

    verdict, analysis = decide_verdict(
        post,
        {
            "metadata": meta_res,
            "provenance": ToolResult(score=0.50, finding="First seen.", reliability=0.15),
            "classifier": clf_res,
        },
        skipped_tools={"claim_check": "empty_caption"},
        settings=settings,
    )
    assert verdict.label is VerdictLabel.MANIPULATED
    assert verdict.abstained is False
    assert verdict.confidence == pytest.approx(analysis.p_non_authentic)


def test_zero_reliability_unresolved_conflict_and_cap_dropped_tools_penalty():
    settings = Settings(_env_file=None, calibration_path=Path("/tmp/no_cal.json"))

    # 1. All executed tools have reliability == 0.0 -> UNCERTAIN with confidence == 0.0
    v_zero, _ = decide_verdict(
        make_post(media_type=MediaType.VIDEO),
        {
            "metadata": ToolResult(score=0.50, finding="Unparsed container.", reliability=0.0),
            "classifier": ToolResult(score=0.50, finding="No frames.", reliability=0.0),
        },
        settings=settings,
    )
    assert v_zero.label is VerdictLabel.UNCERTAIN
    assert v_zero.abstained is True
    assert v_zero.confidence == 0.0
    assert all(e.weight == 0.0 for e in v_zero.evidence)

    # 2. Unresolved direct visual conflict (clean camera EXIF vs high synthetic classifier) -> UNCERTAIN
    v_conflict, a_conflict = decide_verdict(
        make_post(),
        {
            "metadata": ToolResult(
                score=0.15,
                finding="Clean camera EXIF.",
                reliability=0.75,
                details={"camera_exif_present": True, "marker_type": "camera_exif"},
            ),
            "classifier": ToolResult(
                score=0.90,
                finding="Strong synthetic visual score.",
                reliability=0.78,
            ),
        },
        settings=settings,
    )
    assert a_conflict.unresolved_visual_conflict is True
    assert v_conflict.label is VerdictLabel.UNCERTAIN
    assert v_conflict.abstained is True

    # 3. cap_dropped_tools lowers fake confidence AND blocks AUTHENTIC on unchecked substantive caption
    fake_tools = {
        "metadata": ToolResult(
            score=0.80,
            finding="Photoshop edit.",
            reliability=0.75,
            details={"marker_type": "editor_software", "camera_exif_present": True},
        )
    }
    v_full, _ = decide_verdict(make_post(), fake_tools, settings=settings)
    v_capped, _ = decide_verdict(
        make_post(), fake_tools, cap_dropped_tools=["claim_check"], settings=settings
    )
    assert v_capped.confidence < v_full.confidence

    auth_tools = {
        "metadata": ToolResult(
            score=0.15,
            finding="Camera EXIF.",
            reliability=0.70,
            details={"camera_exif_present": True, "marker_type": "camera_exif"},
        )
    }
    substantive_post = make_post(
        caption="Central bank officials announced sudden emergency freeze across city branches"
    )
    v_blocked, _ = decide_verdict(
        substantive_post,
        auth_tools,
        cap_dropped_tools=["claim_check"],
        settings=settings,
    )
    assert v_blocked.label is VerdictLabel.UNCERTAIN
    assert v_blocked.abstained is True


def test_orchestrator_082_stop_threshold_with_defaults_and_fitted_calibration_file(tmp_path):
    """Verify 0.82 stop threshold behaves sensibly both without and with a calibration file."""
    post = make_post(caption="")

    # A. No calibration file (defaults slope=1.0, intercept=0.0):
    #    - 1 tool alone (metadata synthetic_ai 0.92, rel=0.90) -> ~0.811 < 0.82 (continues to provenance!)
    #    - 2 corroborating fake tools -> >= 0.83 >= 0.82 (stops on confidence!)
    s_default = Settings(_env_file=None, calibration_path=tmp_path / "absent.json")
    est_default = CalibratedConfidenceEstimator(settings=s_default)

    c_one = est_default.estimate(
        post,
        {
            "metadata": ToolResult(
                score=0.92,
                finding="AI marker",
                reliability=0.90,
                details={"marker_type": "synthetic_ai"},
            )
        },
    )
    assert 0.78 <= c_one.confidence < 0.82

    c_two = est_default.estimate(
        post,
        {
            "metadata": ToolResult(
                score=0.76,
                finding="Photoshop",
                reliability=0.75,
                details={"marker_type": "editor_software"},
            ),
            "provenance": ToolResult(
                score=0.82,
                finding="Edited copy",
                reliability=0.80,
                details={"edited_copy_count": 1},
            ),
        },
    )
    assert c_two.confidence >= 0.82

    # B. With a dev-fitted calibration file (steeper slope=1.20, intercept=0.05):
    cal_file = write_calibration_file(
        CalibrationParams(version="platt-dev-v1", fitted=True, slope=1.20, intercept=0.05),
        tmp_path / "calibration.json",
    )
    loaded = load_calibration(cal_file)
    assert loaded.fitted is True and loaded.slope == pytest.approx(1.20)

    s_fitted = Settings(_env_file=None, calibration_path=cal_file)
    est_fitted = CalibratedConfidenceEstimator(settings=s_fitted)
    c_fitted = est_fitted.estimate(
        post,
        {
            "metadata": ToolResult(
                score=0.92,
                finding="AI marker",
                reliability=0.90,
                details={"marker_type": "synthetic_ai"},
            )
        },
    )
    assert c_fitted.confidence >= 0.82
    assert c_fitted.confidence > c_one.confidence


# ---------------------------------------------------------------- MongoDB seeding, versioning & crash recovery
async def _mongo_verdict_and_crash_recovery_scenario(tmp_path: Path) -> str:
    client = AsyncMongoClient(URI, serverSelectionTimeoutMS=1000, tz_aware=True)
    try:
        await client.admin.command("ping")
    except Exception:
        await client.close()
        return "skip"

    try:
        await client.drop_database(TEST_DB)
        db = client[TEST_DB]
        await appdb.ensure_indexes(db)

        # 1. Concurrent startup seeding of tool_weights v1 must never duplicate rows
        await asyncio.gather(
            appdb.seed_default_tool_weights(db),
            appdb.seed_default_tool_weights(db),
            appdb.seed_default_tool_weights(db),
        )
        w_docs = await db[Collections.TOOL_WEIGHTS].find({}, {"_id": 0}).to_list(length=20)
        assert len(w_docs) == 4
        assert {d["tool"] for d in w_docs} == {"metadata", "provenance", "classifier", "claim_check"}

        # Insert version-2 override for metadata and verify verdict uses v2 and logs version map
        v2_row = ToolWeight(tool="metadata", weight=1.25, version=2, reason="reviewer_override_test")
        await db[Collections.TOOL_WEIGHTS].insert_one(v2_row.model_dump(mode="json"))

        cleanup_jpg = _write_apple_cleanup_noisy_jpeg(tmp_path / "m_cleanup.jpg")
        settings = Settings(
            _env_file=None,
            trusted_facts_path=DEFAULT_FACTS,
            calibration_path=tmp_path / "no_cal.json",
            orchestrator_claim_timeout_s=30.0,
        )
        post = make_post(post_id="crash_mid_verdict", media_path=str(cleanup_jpg), caption="")
        await db[Collections.POSTS].insert_one(post.model_dump(mode="json"))

        # 2. Simulate a worker crash AFTER verdict upsert & status update, right BEFORE
        #    marking the step-1 claim "completed" (and revert post status to INVESTIGATING
        #    to simulate crashing right between verdict upsert and post COMPLETED update!).
        async def simulate_crash_before_claim_completed():
            await db[Collections.POSTS].update_one(
                {"post_id": post.post_id},
                {"$set": {"pipeline_status": PipelineStatus.INVESTIGATING.value}},
            )
            raise RuntimeError("simulated worker crash between verdict upsert and COMPLETED!")

        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await orchestrator.investigate_post(
                post,
                db=db,
                settings=settings,
                finalize_verdict=True,
                before_complete_claim_hook=simulate_crash_before_claim_completed,
                now=BASE_TIME,
            )

        # Verify partial crash state: verdict already exists in DB, post is still INVESTIGATING,
        # and step-1 claim_state is still "in_progress"!
        first_verdict = await db[Collections.VERDICTS].find_one({"post_id": post.post_id}, {"_id": 0})
        assert first_verdict is not None
        first_verdict_id = first_verdict["verdict_id"]
        stuck_post = await db[Collections.POSTS].find_one({"post_id": post.post_id}, {"_id": 0})
        assert stuck_post["pipeline_status"] == PipelineStatus.INVESTIGATING.value
        step1_log = await db[Collections.AGENT_LOGS].find_one(
            {"post_id": post.post_id, "step_sequence": 1}, {"_id": 0}
        )
        assert step1_log["tool_input"]["claim_state"] == "in_progress"

        # 3. Rerun after timeout (+45s > 30s): recovers cleanly, idempotently upserts verdict
        #    (preserving verdict_id), transitions post to COMPLETED, and marks claim completed LAST!
        recovered = await orchestrator.run_once(
            db, settings=settings, now=BASE_TIME + timedelta(seconds=45)
        )
        assert len(recovered) == 1
        assert recovered[0].recovered_stale_claim is True
        assert recovered[0].verdict is not None
        assert recovered[0].verdict.label is VerdictLabel.MANIPULATED

        final_verdicts = await db[Collections.VERDICTS].find({"post_id": post.post_id}, {"_id": 0}).to_list(10)
        assert len(final_verdicts) == 1
        assert final_verdicts[0]["verdict_id"] == first_verdict_id

        final_post = await db[Collections.POSTS].find_one({"post_id": post.post_id}, {"_id": 0})
        assert final_post["pipeline_status"] == PipelineStatus.COMPLETED.value

        all_logs = await (
            db[Collections.AGENT_LOGS]
            .find({"post_id": post.post_id}, {"_id": 0})
            .sort([("step_sequence", 1)])
            .to_list(20)
        )
        assert all_logs[0]["tool_input"]["claim_state"] == "completed"
        verdict_log = all_logs[-1]
        assert verdict_log["tool_name"] == "verdict"
        assert verdict_log["tool_output"]["tool_weight_versions"]["metadata"] == 2
        assert verdict_log["tool_output"]["tool_weight_versions"]["provenance"] == 1
        return "ok"
    finally:
        await client.drop_database(TEST_DB)
        await client.close()


@pytest.mark.integration
def test_mongo_tool_weights_seeding_version_audit_and_mid_step_crash_recovery(tmp_path):
    if run(_mongo_verdict_and_crash_recovery_scenario(tmp_path)) == "skip":
        pytest.skip("MongoDB not reachable")

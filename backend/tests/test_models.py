import pytest
from pydantic import ValidationError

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
    Review,
    ReviewAction,
    SelfCheckInfo,
    ToolResult,
    ToolWeight,
    VariantCheck,
    Verdict,
    VerdictLabel,
)


def make_post(**kw):
    base = dict(
        platform_type=PlatformType.SOCIAL,
        author_handle="@sim_user",
        author_followers=120,
        account_age_days=30,
        caption="hello",
        media_path="data/authentic/x.jpg",
        media_type=MediaType.IMAGE,
    )
    base.update(kw)
    return Post(**base)


def test_post_defaults_and_roundtrip():
    p = make_post()
    assert p.pipeline_status is PipelineStatus.NEW
    assert p.triage_score is None and p.post_id
    doc = p.model_dump(mode="json")
    assert doc["platform_type"] == "social"
    assert Post.model_validate(doc) == p


def test_post_rejects_bad_values():
    with pytest.raises(ValidationError):
        make_post(platform_type="email")
    with pytest.raises(ValidationError):
        make_post(author_followers=-1)
    with pytest.raises(ValidationError):
        make_post(unexpected="field")


def test_verdict_and_contract():
    v = Verdict(
        post_id="p1",
        label=VerdictLabel.AI_GENERATED,
        confidence=0.8,
        priority_score=0.6,
        summary="Looks synthetic.",
        evidence=[Evidence(tool="classifier", finding="high AI score", weight=0.5)],
        counterfactual="Valid camera EXIF would lower this.",
    )
    assert v.human_review_state is HumanReviewState.PENDING
    assert v.fragile is False
    c = v.to_contract().model_dump(mode="json")
    assert set(c) == {
        "post_id", "label", "confidence", "priority", "summary",
        "evidence", "abstained", "fragile", "self_check", "counterfactual",
    }
    assert c["priority"] == 0.6 and c["label"] == "AI_GENERATED" and c["fragile"] is False
    with pytest.raises(ValidationError):
        Verdict(post_id="p", label="FAKE", confidence=0.5, priority_score=0.1, summary="")
    with pytest.raises(ValidationError):
        Verdict(post_id="p", label="UNCERTAIN", confidence=1.5, priority_score=0.1, summary="")


def test_other_collections():
    AgentLog(post_id="p1", step_sequence=0, tool_name="metadata")
    Review(verdict_id="v1", action=ReviewAction.OVERRIDE, new_label=VerdictLabel.AUTHENTIC)
    ProvenanceEdge(source_post="a", target_post="b", hash_distance=3,
                   relation=ProvenanceRelation.EDITED_COPY)
    ToolWeight(tool="classifier", weight=1.0, version=1)
    CampaignAlert(
        anchor_post_id="p0",
        post_ids=["p0", "p1", "p2"],
        author_handles=["@a", "@b", "@c"],
        platform_types=[PlatformType.SOCIAL, PlatformType.MESSAGING],
        young_account_count=3,
        verdict_labels={"p0": VerdictLabel.AI_GENERATED},
        severity="high",
    )
    SelfCheckInfo(
        ran_perturbation_test=True,
        variants=[VariantCheck(variant="jpeg_q65", classifier_score=0.2, resulting_label=VerdictLabel.AUTHENTIC, flipped=True)],
        flipped_variants=["jpeg_q65"],
    )
    r = ToolResult(score=0.2, finding="no anomalies", reliability=0.7)
    assert r.details == {}
    with pytest.raises(ValidationError):
        ToolResult(score=2.0, finding="x", reliability=0.5)


def test_all_app_modules_import():
    import importlib

    for name in [
        "app.main", "app.api", "app.config", "app.db", "app.models", "app.llm",
        "app.watcher", "app.triage", "app.orchestrator", "app.verdict", "app.campaign",
        "app.reviews",
        "simulator.run", "simulator.manifest", "scripts.validate_manifest", "app.tools.metadata", "app.tools.provenance",
        "app.tools.classifier", "app.tools.claim_check",
        "eval.schemas", "eval.tune_triage", "eval.fit_calibration",
    ]:
        importlib.import_module(name)

from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest

from app.config import REPO_ROOT, Settings
from app.llm import LLMResponse, Message
from app.models import MediaType, PlatformType, Post
from app.tools import claim_check

DEFAULT_FACTS = REPO_ROOT / "data" / "trusted_facts.json"


def run(coro):
    return asyncio.run(coro)


def make_post(caption: str) -> Post:
    return Post(
        platform_type=PlatformType.SOCIAL,
        author_handle="@poster",
        author_followers=300,
        account_age_days=180,
        caption=caption,
        media_type=MediaType.TEXT,
    )


def test_trusted_facts_file_includes_distractors_and_unrelated_entries():
    facts = claim_check.load_trusted_facts(DEFAULT_FACTS)
    assert len(facts) >= 12
    topics = " | ".join(f.topic for f in facts)
    assert "Distractor" in topics
    assert "Unrelated" in topics


def test_planted_false_claims_score_high_without_network_or_distractor_confusion(monkeypatch):
    def forbid_net(*_a, **_kw):
        raise AssertionError("claim_check must never perform network requests")

    monkeypatch.setattr(socket, "create_connection", forbid_net)
    monkeypatch.setattr(httpx.AsyncClient, "post", forbid_net)

    settings = Settings(_env_file=None, llm_provider="mock", trusted_facts_path=DEFAULT_FACTS)

    # Planted misleading_context claim about capital flooding "today" (vs 2019 archive fact)
    planted_flood = make_post("BREAKING: severe flood today in the capital Central Avenue!")
    res_flood = run(claim_check.run(planted_flood, settings=settings))
    assert res_flood.score == pytest.approx(0.88)
    assert res_flood.reliability == pytest.approx(0.85)
    assert res_flood.details["matched_fact_id"] == "FACT-CAPITAL-FLOOD-2019"
    assert res_flood.details["extraction_source"] == "mock_fallback"

    # Planted false claim about Rivergate dam collapsing (must NOT match Old Mill weir distractor)
    planted_dam = make_post("Rivergate hydroelectric dam collapsed, evacuate immediately!")
    res_dam = run(claim_check.run(planted_dam, settings=settings))
    assert res_dam.score == pytest.approx(0.88)
    assert res_dam.details["matched_fact_id"] == "FACT-RIVERGATE-DAM-INTACT"


def test_authentic_aligned_and_debunking_and_casual_captions():
    settings = Settings(_env_file=None, llm_provider="mock", trusted_facts_path=DEFAULT_FACTS)

    # Authentic caption aligned with verified fact
    aligned = make_post("Archive historical photo of the August 2019 flood in the capital.")
    r_aligned = run(claim_check.run(aligned, settings=settings))
    assert r_aligned.score == pytest.approx(0.18)
    assert r_aligned.reliability == pytest.approx(0.60)
    assert r_aligned.details["matched_fact_id"] == "FACT-CAPITAL-FLOOD-2019"

    # Authentic debunking caption negating the false cue ("not today")
    debunk = make_post("2019 archive flood photo in the capital — this was not today.")
    r_debunk = run(claim_check.run(debunk, settings=settings))
    assert r_debunk.score == pytest.approx(0.18)

    # Everyday authentic personal caption matches zero facts -> neutral low-reliability
    casual = make_post("Sunset at the lake today with our team after the match")
    r_casual = run(claim_check.run(casual, settings=settings))
    assert r_casual.score == pytest.approx(0.50)
    assert r_casual.reliability == pytest.approx(0.10)
    assert r_casual.details["match_status"] == "unmatched"

    # Empty caption -> zero reliability
    empty = run(claim_check.run(make_post("   "), settings=settings))
    assert empty.score == 0.50 and empty.reliability == 0.0


def test_claim_extraction_routes_through_llm_and_falls_back_on_error():
    settings = Settings(_env_file=None, trusted_facts_path=DEFAULT_FACTS)
    calls: list[list[Message]] = []

    class StructuredStubLLM:
        name = "stub_llm"

        async def complete(self, messages: list[Message], *, json_mode: bool = False) -> LLMResponse:
            assert json_mode is True
            calls.append(messages)
            payload = {
                "has_claim": True,
                "claims": ["Central Bank froze withdrawals across retail accounts"],
                "keywords": ["central bank", "withdrawals"],
                "time_refs": ["today"],
                "numbers": [],
            }
            return LLMResponse(
                text=json.dumps(payload), provider=self.name, model="stub-1", data=payload
            )

    # Caption paraphrases "Reserve institution locked cash machines"; structured LLM normalizes it
    res = run(
        claim_check.run(
            make_post("Reserve institution locked cash machines"),
            settings=settings,
            llm=StructuredStubLLM(),
        )
    )
    assert len(calls) == 1
    assert res.details["extraction_source"] == "llm"
    assert res.details["matched_fact_id"] == "FACT-CENTRAL-BANK-RATE-HOLD"
    assert res.score == pytest.approx(0.88)

    class BrokenLLM:
        name = "broken"

        async def complete(self, messages: list[Message], *, json_mode: bool = False) -> LLMResponse:
            raise RuntimeError("simulated timeout")

    res_fallback = run(
        claim_check.run(
            make_post("Central Bank froze withdrawals across accounts!"),
            settings=settings,
            llm=BrokenLLM(),
        )
    )
    assert res_fallback.details["extraction_source"] == "mock_fallback"
    assert res_fallback.score == pytest.approx(0.88)

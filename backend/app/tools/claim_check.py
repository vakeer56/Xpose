"""Claim check forensic tool (offline caption verification against local trusted facts).

Hard rules:
* Reads ONLY the local JSON corpus at ``settings.trusted_facts_path`` (zero network calls).
* Routes structured claim extraction through ``app.llm`` (``get_llm(settings)``), falling
  back deterministically to local rule-based extraction whenever ``LLM_PROVIDER=mock``
  or when an external LLM returns non-conforming output.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pymongo.asynchronous.database import AsyncDatabase

from app.config import Settings, get_settings
from app.llm import LLMProvider, Message, get_llm
from app.models import Post, ToolResult

_WORD_RE = re.compile(r"[a-z0-9%.]+")
_YEAR_OR_NUM_RE = re.compile(r"\b(?:\d[\d,.%]*)\b")
_NEGATION_WORDS = frozenset({"not", "no", "never", "neither", "false", "fake", "debunked", "hoax"})
_TIME_TOKENS = frozenset({
    "today", "tonight", "now", "breaking", "live", "morning", "yesterday", "archive", "historical",
})


class TrustedFact(BaseModel):
    fact_id: str
    topic: str
    required_groups: list[list[str]]
    verified_claim: str
    contradiction_cues: list[str] = Field(default_factory=list)
    supporting_cues: list[str] = Field(default_factory=list)
    source: str


class ExtractedClaims(BaseModel):
    has_claim: bool = False
    claims: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    time_refs: list[str] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)
    extraction_source: str = "mock_fallback"


# Cache parsed trusted facts by (resolved_path, mtime_ns)
_FACTS_CACHE: dict[tuple[str, int], list[TrustedFact]] = {}

_EXTRACTION_SYSTEM_PROMPT = (
    "Extract verifiable factual assertions from the post caption. "
    "Respond ONLY with JSON matching: "
    '{"has_claim": bool, "claims": [str], "keywords": [str], "time_refs": [str], "numbers": [str]}.'
)


def load_trusted_facts(path: Path) -> list[TrustedFact]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns)
    cached = _FACTS_CACHE.get(key)
    if cached is not None:
        return cached

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    entries = raw.get("facts", raw) if isinstance(raw, dict) else raw
    facts = [TrustedFact.model_validate(item) for item in entries]
    _FACTS_CACHE.clear()
    _FACTS_CACHE[key] = facts
    return facts


def _fallback_extract(caption: str) -> ExtractedClaims:
    low = caption.lower()
    words = _WORD_RE.findall(low)
    keywords = list(dict.fromkeys(w for w in words if len(w) >= 3))
    time_refs = [w for w in words if w in _TIME_TOKENS or re.fullmatch(r"(19|20)\d{2}", w)]
    numbers = _YEAR_OR_NUM_RE.findall(low)
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", caption) if len(s.strip()) >= 8]
    has_claim = bool(sentences) and (len(keywords) >= 3 or bool(time_refs) or bool(numbers))
    return ExtractedClaims(
        has_claim=has_claim,
        claims=sentences,
        keywords=keywords,
        time_refs=list(dict.fromkeys(time_refs)),
        numbers=list(dict.fromkeys(numbers)),
        extraction_source="mock_fallback",
    )


async def extract_claims(caption: str, llm: LLMProvider) -> ExtractedClaims:
    """Route claim extraction through ``app.llm`` with deterministic mock/error fallback."""
    fallback = _fallback_extract(caption)
    try:
        resp = await llm.complete(
            [
                Message(role="system", content=_EXTRACTION_SYSTEM_PROMPT),
                Message(role="user", content=caption),
            ],
            json_mode=True,
        )
    except Exception:  # noqa: BLE001 - never fail tool execution if LLM provider errors
        return fallback

    data = resp.data
    if not isinstance(data, dict) or data.get("mock") is True:
        return fallback

    claims = [str(x).strip() for x in (data.get("claims") or []) if str(x).strip()]
    llm_kw = [str(x).lower().strip() for x in (data.get("keywords") or []) if str(x).strip()]
    llm_time = [str(x).lower().strip() for x in (data.get("time_refs") or []) if str(x).strip()]
    llm_nums = [str(x).lower().strip() for x in (data.get("numbers") or []) if str(x).strip()]

    if not claims and "has_claim" not in data:
        return fallback

    return ExtractedClaims(
        has_claim=bool(data.get("has_claim", bool(claims))),
        claims=claims or fallback.claims,
        keywords=list(dict.fromkeys([*llm_kw, *fallback.keywords])),
        time_refs=list(dict.fromkeys([*llm_time, *fallback.time_refs])),
        numbers=list(dict.fromkeys([*llm_nums, *fallback.numbers])),
        extraction_source="llm",
    )


def _phrase_in_text(phrase: str, haystack: str) -> bool:
    p = re.escape(phrase.strip().lower())
    return bool(re.search(rf"(?<![a-z0-9]){p}(?![a-z0-9])", haystack))


def _is_negated_cue(cue: str, haystack: str) -> bool:
    """Return True if ``cue`` only appears immediately preceded (within 3 words) by a negation."""
    p = re.escape(cue.strip().lower())
    matches = list(re.finditer(rf"(?<![a-z0-9]){p}(?![a-z0-9])", haystack))
    if not matches:
        return False
    for m in matches:
        prefix = haystack[max(0, m.start() - 32) : m.start()]
        prev_words = _WORD_RE.findall(prefix)[-3:]
        if not (set(prev_words) & _NEGATION_WORDS):
            return False  # at least one un-negated occurrence exists
    return True


def _match_fact(
    fact: TrustedFact,
    search_blob: str,
    caption_low: str,
) -> dict[str, Any] | None:
    """Return match record if every ``required_group`` in ``fact`` matches ``search_blob``."""
    matched_anchors: list[str] = []
    for group in fact.required_groups:
        hit = next((term for term in group if _phrase_in_text(term, search_blob)), None)
        if hit is None:
            return None
        matched_anchors.append(hit)

    # Check contradiction cues against the raw caption (respecting local negation) and LLM claims
    contradictions = [
        cue
        for cue in fact.contradiction_cues
        if _phrase_in_text(cue, search_blob) and not _is_negated_cue(cue, caption_low)
    ]
    supports = [
        cue
        for cue in fact.supporting_cues
        if _phrase_in_text(cue, search_blob) and not _is_negated_cue(cue, caption_low)
    ]

    if contradictions:
        verdict = "contradicts"
    elif supports:
        verdict = "supports"
    else:
        verdict = "topic_only"

    specificity = len(fact.required_groups) * 10 + len(contradictions) * 3 + len(supports) * 2
    return {
        "fact": fact,
        "verdict": verdict,
        "matched_anchors": matched_anchors,
        "contradiction_hits": contradictions,
        "supporting_hits": supports,
        "specificity": specificity,
    }


async def run(
    post: Post,
    *,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    llm: LLMProvider | None = None,
) -> ToolResult:
    """Extract caption claims via ``app.llm`` and verify offline against ``trusted_facts.json``."""
    del db
    s = settings or get_settings()
    caption = (post.caption or "").strip()

    if not caption:
        return ToolResult(
            score=0.50,
            finding="Post has an empty caption; no textual claim to check.",
            reliability=0.0,
            details={"applicable": False, "reason": "empty_caption"},
        )

    try:
        facts = load_trusted_facts(s.trusted_facts_path)
    except OSError as exc:
        return ToolResult(
            score=0.50,
            finding="Local trusted-facts corpus could not be read; claim check abstained.",
            reliability=0.0,
            details={"applicable": True, "error": str(exc)},
        )

    provider = llm if llm is not None else get_llm(s)
    extracted = await extract_claims(caption, provider)

    caption_low = caption.lower()
    search_blob = " \n ".join(
        [
            caption_low,
            " ".join(c.lower() for c in extracted.claims),
            " ".join(extracted.keywords),
            " ".join(extracted.time_refs),
            " ".join(extracted.numbers),
        ]
    )

    matches = [
        m
        for fact in facts
        if (m := _match_fact(fact, search_blob, caption_low)) is not None
    ]

    base_details: dict[str, Any] = {
        "applicable": True,
        "extraction_source": extracted.extraction_source,
        "llm_provider": provider.name,
        "extracted_claims": extracted.claims,
        "extracted_time_refs": extracted.time_refs,
        "facts_corpus_size": len(facts),
        "candidate_fact_ids": [m["fact"].fact_id for m in matches],
    }

    if not matches:
        return ToolResult(
            score=0.50,
            finding="Caption does not match any event or claim in the local trusted-facts corpus.",
            reliability=0.10,
            details={**base_details, "match_status": "unmatched"},
        )

    priority_order = {"contradicts": 2, "supports": 1, "topic_only": 0}
    best = max(matches, key=lambda m: (priority_order[m["verdict"]], m["specificity"]))
    fact: TrustedFact = best["fact"]

    match_details = {
        **base_details,
        "match_status": best["verdict"],
        "matched_fact_id": fact.fact_id,
        "matched_topic": fact.topic,
        "matched_anchors": best["matched_anchors"],
        "contradiction_hits": best["contradiction_hits"],
        "supporting_hits": best["supporting_hits"],
        "verified_claim": fact.verified_claim,
        "source": fact.source,
    }

    if best["verdict"] == "contradicts":
        cues = ", ".join(best["contradiction_hits"])
        return ToolResult(
            score=0.88,
            finding=(
                f"Caption contradicts trusted fact {fact.fact_id} on cues [{cues}]. "
                f"Verified record: {fact.verified_claim} ({fact.source})."
            ),
            reliability=0.85,
            details=match_details,
        )

    if best["verdict"] == "supports":
        return ToolResult(
            score=0.18,
            finding=(
                f"Caption aligns with trusted fact {fact.fact_id}: "
                f"{fact.verified_claim} ({fact.source})."
            ),
            reliability=0.60,
            details=match_details,
        )

    return ToolResult(
        score=0.50,
        finding=(
            f"Caption references topic '{fact.topic}' ({fact.fact_id}) without making "
            "a specific claim confirming or contradicting the verified record."
        ),
        reliability=0.20,
        details=match_details,
    )

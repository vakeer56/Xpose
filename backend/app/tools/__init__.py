"""Forensic tools package.

Every tool implements ``async def run(post: Post, ...) -> ToolResult``:
* ``metadata``: EXIF, PNG/XMP generation tags, and video container metadata.
* ``provenance``: 8x8-bit banded perceptual dHash + SHA-256 duplicate/edited-copy graph.
* ``classifier``: swappable AI-media visual classifier with deterministic offline mock.
* ``claim_check``: LLM-routed claim extraction verified offline against local trusted facts.
"""

from __future__ import annotations

from typing import Protocol

from pymongo.asynchronous.database import AsyncDatabase

from app.config import Settings
from app.models import Post, ToolResult
from app.tools import claim_check, classifier, metadata, provenance


class ForensicTool(Protocol):
    async def run(
        self,
        post: Post,
        *,
        db: AsyncDatabase | None = None,
        settings: Settings | None = None,
    ) -> ToolResult: ...


TOOL_REGISTRY: dict[str, ForensicTool] = {
    "metadata": metadata,
    "provenance": provenance,
    "classifier": classifier,
    "claim_check": claim_check,
}

__all__ = [
    "ForensicTool",
    "TOOL_REGISTRY",
    "claim_check",
    "classifier",
    "metadata",
    "provenance",
]

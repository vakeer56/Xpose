"""Ground-truth schema. EVALUATION ONLY.

Agent code under ``app/`` must never import this module or query the
``ground_truth`` collection (enforced by tests/test_isolation.py).
Written by the feed simulator; read only by eval scripts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.models import VerdictLabel

GROUND_TRUTH_COLLECTION = "ground_truth"


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    post_id: str
    label: VerdictLabel
    fake_type: str | None = None
    # Phase 1 additions (eval-only metadata, never stored on posts):
    is_fake: bool = False
    campaign_id: str | None = None
    generator: str | None = None
    split: str | None = None
    source_file: str | None = None  # manifest path of the original media

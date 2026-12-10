"""Ground-truth schema. EVALUATION ONLY.

Agent code under ``app/`` must never import this module or query the
``ground_truth`` collection (enforced by tests/test_isolation.py).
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

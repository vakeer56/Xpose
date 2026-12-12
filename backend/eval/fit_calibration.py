"""Fit Platt logistic calibration parameters on the ``dev`` split ONLY.

EVALUATION / OFFLINE CALIBRATION ONLY:
* Reads ``ground_truth`` filtered strictly to ``split == "dev"``.
* NEVER touches the held-out ``test`` split (or unlabeled rows).
* Falls back cleanly to default parameters — and states so clearly in stdout —
  when the ``dev`` split is too small or contains only a single class.
* Writes runtime parameters to ``data/calibration.json`` (or ``--output PATH``),
  which ``app/verdict.py`` loads without ever accessing ``ground_truth``.

Usage (from backend/):
    uv run python -m eval.fit_calibration [--output ../data/calibration.json]
"""

from __future__ import annotations

import argparse
import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from app import db as appdb
from app.config import get_settings
from app.db import Collections
from app.models import AgentLog, Post, ToolResult
from app.tools import TOOL_REGISTRY
from app.verdict import (
    ActiveToolWeights,
    CalibrationParams,
    default_active_tool_weights,
    fuse_tool_results,
    load_active_tool_weights,
)
from eval.schemas import GROUND_TRUTH_COLLECTION, GroundTruth

MIN_DEV_SAMPLES = 10
MIN_CLASS_SAMPLES = 2
L2_PRIOR_REG = 0.05


@dataclass(frozen=True)
class CalibrationSample:
    post_id: str
    penalized_logit: float
    has_directional_evidence: bool
    is_fake: bool


@dataclass(frozen=True)
class FitReport:
    params: CalibrationParams
    total_dev: int
    fake_count: int
    authentic_count: int
    brier_before: float | None
    brier_after: float | None
    ece_before: float | None
    ece_after: float | None
    message: str


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    if len(probs) == 0:
        return 0.0
    return float(np.mean((probs - targets) ** 2))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 5) -> float:
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(targets[mask]))
        ece += (count / n) * abs(avg_conf - avg_acc)
    return float(ece)


def filter_strict_dev_ground_truth(
    ground_truth: Mapping[str, GroundTruth],
    *,
    split: str = "dev",
) -> dict[str, GroundTruth]:
    """Return ONLY ``split == 'dev'`` ground-truth rows; reject held-out splits."""
    if split != "dev":
        raise ValueError(
            f"Calibration fitting is strictly restricted to split='dev' (got {split!r}); "
            "held-out splits must never be used for calibration."
        )
    return {pid: gt for pid, gt in ground_truth.items() if gt.split == "dev"}


def fit_platt_parameters(
    samples: Sequence[CalibrationSample],
    *,
    min_samples: int = MIN_DEV_SAMPLES,
    min_class_samples: int = MIN_CLASS_SAMPLES,
    l2_reg: float = L2_PRIOR_REG,
) -> FitReport:
    """Fit ``P(non-authentic) = sigmoid(slope * z + intercept)`` or fall back to defaults."""
    total = len(samples)
    fakes = sum(1 for s in samples if s.is_fake)
    authentic = total - fakes

    if total == 0:
        reason = "dev split is empty (n=0)"
    elif fakes == 0 or authentic == 0:
        reason = f"dev split has only one class (fake={fakes}, authentic={authentic})"
    elif total < min_samples:
        reason = f"dev split is too small (n={total} < min_samples={min_samples})"
    elif fakes < min_class_samples or authentic < min_class_samples:
        reason = (
            f"dev split has fewer than {min_class_samples} examples in a class "
            f"(fake={fakes}, authentic={authentic})"
        )
    else:
        reason = ""

    if reason:
        params = CalibrationParams(
            version="default-fallback-v1",
            fitted=False,
            slope=1.0,
            intercept=0.0,
            dev_sample_count=total,
            fallback_reason=reason,
        )
        msg = (
            f"FALLBACK TO DEFAULTS: {reason}. "
            "Writing identity calibration (slope=1.0000, intercept=0.0000)."
        )
        return FitReport(
            params=params,
            total_dev=total,
            fake_count=fakes,
            authentic_count=authentic,
            brier_before=None,
            brier_after=None,
            ece_before=None,
            ece_after=None,
            message=msg,
        )

    z = np.array([s.penalized_logit for s in samples], dtype=np.float64)
    has_dir = np.array([s.has_directional_evidence for s in samples], dtype=bool)
    y = np.array([1.0 if s.is_fake else 0.0 for s in samples], dtype=np.float64)

    def predict_probs(slope: float, intercept: float) -> np.ndarray:
        p = _sigmoid_arr(slope * z + intercept)
        # Posts with zero directional evidence remain anchored at 0.50
        return np.where(has_dir, p, 0.50)

    p_before = predict_probs(1.0, 0.0)
    brier_pre = round(brier_score(p_before, y), 4)
    ece_pre = round(expected_calibration_error(p_before, y), 4)

    def objective(theta: np.ndarray) -> float:
        a, b = float(theta[0]), float(theta[1])
        probs = np.clip(predict_probs(a, b), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
        prior_penalty = l2_reg * ((a - 1.0) ** 2 + b ** 2)
        return nll + prior_penalty

    opt = minimize(
        objective,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.25, 4.0), (-2.5, 2.5)],
    )
    slope = round(float(opt.x[0]), 4)
    intercept = round(float(opt.x[1]), 4)
    if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0:
        slope, intercept = 1.0, 0.0

    p_after = predict_probs(slope, intercept)
    brier_post = round(brier_score(p_after, y), 4)
    ece_post = round(expected_calibration_error(p_after, y), 4)

    params = CalibrationParams(
        version="platt-dev-v1",
        fitted=True,
        slope=slope,
        intercept=intercept,
        dev_sample_count=total,
        fallback_reason=None,
    )
    msg = (
        f"FITTED Platt calibration on dev split (n={total}, fake={fakes}, authentic={authentic}): "
        f"slope={slope:.4f}, intercept={intercept:.4f} "
        f"[Brier {brier_pre:.4f} -> {brier_post:.4f}, ECE {ece_pre:.4f} -> {ece_post:.4f}]"
    )
    return FitReport(
        params=params,
        total_dev=total,
        fake_count=fakes,
        authentic_count=authentic,
        brier_before=brier_pre,
        brier_after=brier_post,
        ece_before=ece_pre,
        ece_after=ece_post,
        message=msg,
    )


def extract_results_from_logs(
    logs: Sequence[AgentLog],
) -> tuple[dict[str, ToolResult], list[str]]:
    """Reconstruct executed ``tool_results`` and ``cap_dropped_tools`` from ``agent_logs``."""
    tool_results: dict[str, ToolResult] = {}
    cap_dropped: list[str] = []
    for row in sorted(logs, key=lambda r: r.step_sequence):
        if row.step_sequence < 1 or row.tool_name in ("triage", "verdict", "__claim__"):
            continue
        if row.tool_output.get("skipped") is True:
            if row.tool_output.get("dropped_by_cap") is True:
                cap_dropped.append(row.tool_name)
            continue
        if "score" in row.tool_output and "reliability" in row.tool_output:
            tool_results[row.tool_name] = ToolResult.model_validate(row.tool_output)
    return tool_results, cap_dropped


async def collect_dev_samples_from_db(
    db,
    *,
    tool_weights: ActiveToolWeights | None = None,
) -> list[CalibrationSample]:
    """Build calibration samples exclusively from ``split == 'dev'`` posts in MongoDB."""
    s = get_settings()
    tw = tool_weights or await load_active_tool_weights(db)
    identity_cal = CalibrationParams()

    raw_gt = await db[GROUND_TRUTH_COLLECTION].find({"split": "dev"}, {"_id": 0}).to_list(length=None)
    gt_full = {d["post_id"]: GroundTruth.model_validate(d) for d in raw_gt}
    dev_gt = filter_strict_dev_ground_truth(gt_full, split="dev")
    if not dev_gt:
        return []

    dev_ids = list(dev_gt.keys())
    raw_posts = await (
        db[Collections.POSTS]
        .find({"post_id": {"$in": dev_ids}}, {"_id": 0})
        .sort([("ingested_at", 1)])
        .to_list(length=None)
    )
    raw_logs = await (
        db[Collections.AGENT_LOGS]
        .find({"post_id": {"$in": dev_ids}}, {"_id": 0})
        .to_list(length=None)
    )
    logs_by_post: dict[str, list[AgentLog]] = {}
    for ld in raw_logs:
        parsed_log = AgentLog.model_validate(ld)
        logs_by_post.setdefault(parsed_log.post_id, []).append(parsed_log)

    samples: list[CalibrationSample] = []
    for pd in raw_posts:
        post = Post.model_validate(pd)
        gt = dev_gt.get(post.post_id)
        if gt is None:
            continue

        tool_results, cap_dropped = extract_results_from_logs(logs_by_post.get(post.post_id, []))
        if not tool_results:
            # Post hasn't run through orchestrator (e.g. marked TRIAGED_SAFE); run eligible tools
            for t_name, tool_mod in TOOL_REGISTRY.items():
                if post.media_type.value == "text" and t_name != "claim_check":
                    continue
                if t_name == "claim_check" and not (post.caption or "").strip():
                    continue
                tool_results[t_name] = await tool_mod.run(post, db=db, settings=s)

        analysis = fuse_tool_results(
            post,
            tool_results,
            cap_dropped_tools=cap_dropped,
            tool_weights=tw,
            calibration=identity_cal,
            settings=s,
        )
        samples.append(
            CalibrationSample(
                post_id=post.post_id,
                penalized_logit=analysis.penalized_logit,
                has_directional_evidence=analysis.directional_weight > 0.0,
                is_fake=gt.is_fake,
            )
        )
    return samples


def write_calibration_file(params: CalibrationParams, output_path: Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(params.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return dest


async def _run_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    db = appdb.get_db(settings)
    try:
        tw = await load_active_tool_weights(db)
        samples = await collect_dev_samples_from_db(db, tool_weights=tw)
    finally:
        await appdb.close()

    report = fit_platt_parameters(
        samples,
        min_samples=args.min_samples,
        min_class_samples=args.min_class_samples,
    )
    dest = write_calibration_file(report.params, args.output)
    print(report.message)
    print(f"Wrote calibration parameters to {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=s.calibration_path)
    ap.add_argument("--min-samples", type=int, default=MIN_DEV_SAMPLES)
    ap.add_argument("--min-class-samples", type=int, default=MIN_CLASS_SAMPLES)
    args = ap.parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline evaluation report over simulated/evaluated posts.

EVALUATION ONLY:
* Reads ``ground_truth`` alongside ``posts``, ``agent_logs``, ``verdicts``, and ``campaigns``.
* Re-scores each post deterministically from logged forensic ``tool_results`` using a pinned
  ``tool_weights`` version (default ``settings.tool_weights_version or 1``) so live reviewer
  overrides during a demo never alter the reported numbers.
* Reports binary Precision, Recall, and Authentic False-Alarm Rate both excluding and counting
  ``UNCERTAIN`` abstentions as misses, with ``UNCERTAIN`` shown in its own dedicated column.

Usage (from backend/):
    uv run python -m eval.evaluate [--weights-version 1] [--held-out-generator NAME] [--output PATH]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pymongo.asynchronous.database import AsyncDatabase

from app import db as appdb
from app.config import Settings, get_settings
from app.db import Collections
from app.models import AgentLog, CampaignAlert, Post, ToolResult, Verdict, VerdictLabel
from app.verdict import (
    ActiveToolWeights,
    CalibrationParams,
    decide_verdict,
    load_active_tool_weights,
    load_calibration,
)
from eval.fit_calibration import brier_score, expected_calibration_error
from eval.schemas import GROUND_TRUTH_COLLECTION, GroundTruth

_FORENSIC_TOOLS = frozenset({"metadata", "provenance", "classifier", "claim_check"})
_NON_AUTHENTIC_LABELS = frozenset(
    {
        VerdictLabel.AI_GENERATED,
        VerdictLabel.MANIPULATED,
        VerdictLabel.MISLEADING_CONTEXT,
    }
)
MIN_TRUST_TOTAL = 20
MIN_TRUST_CLASS = 5


@dataclass(frozen=True)
class EvaluatedSample:
    post_id: str
    gt_is_fake: bool
    gt_label: VerdictLabel
    gt_fake_type: str | None
    gt_campaign_id: str | None
    gt_generator: str | None
    gt_split: str | None
    pred_label: VerdictLabel
    pred_confidence: float
    p_non_authentic: float
    abstained: bool
    stored_fragile: bool


@dataclass(frozen=True)
class GroupMetrics:
    name: str
    n_total: int
    n_fake: int
    n_authentic: int
    n_uncertain: int
    n_uncertain_fake: int
    n_uncertain_auth: int
    # Abstentions excluded (decided-only)
    n_decided: int
    precision_excl: float | None
    recall_excl: float | None
    false_alarm_excl: float | None
    # Abstentions counted as misses
    precision_incl: float | None
    recall_incl: float | None
    false_alarm_incl: float | None


@dataclass(frozen=True)
class CalibrationBin:
    label: str
    low: float
    high: float
    count: int
    mean_confidence: float | None
    empirical_accuracy: float | None


@dataclass(frozen=True)
class CampaignEvalMetrics:
    planted_campaigns: int
    detected_alerts: int
    matched_planted_campaigns: int
    campaign_recall: float | None
    false_positive_alerts: int


@dataclass
class EvaluationReport:
    llm_provider: str
    classifier_provider: str
    weights_version: int
    weights: dict[str, float]
    calibration_path: str
    calibration_version: str
    calibration_fitted: bool
    total_samples: int
    fragile_count: int
    small_sample_warnings: list[str]
    headline: GroupMetrics
    per_fake_type: list[GroupMetrics]
    splits: list[GroupMetrics]
    held_out_generator_requested: str | None
    held_out_generator_metrics: GroupMetrics | None
    calibration_bins: list[CalibrationBin]
    ece: float | None
    brier: float | None
    campaign_metrics: CampaignEvalMetrics
    notes: list[str] = field(default_factory=list)


def _safe_div(num: int, den: int) -> float | None:
    return (num / den) if den > 0 else None


def compute_group_metrics(name: str, samples: Sequence[EvaluatedSample]) -> GroupMetrics:
    n_total = len(samples)
    n_fake = sum(1 for s in samples if s.gt_is_fake)
    n_auth = n_total - n_fake
    n_unc = sum(1 for s in samples if s.abstained or s.pred_label is VerdictLabel.UNCERTAIN)
    n_unc_fake = sum(
        1 for s in samples if s.gt_is_fake and (s.abstained or s.pred_label is VerdictLabel.UNCERTAIN)
    )
    n_unc_auth = sum(
        1
        for s in samples
        if not s.gt_is_fake and (s.abstained or s.pred_label is VerdictLabel.UNCERTAIN)
    )

    decided = [s for s in samples if not (s.abstained or s.pred_label is VerdictLabel.UNCERTAIN)]
    tp = sum(1 for s in decided if s.gt_is_fake and s.pred_label in _NON_AUTHENTIC_LABELS)
    fp = sum(1 for s in decided if not s.gt_is_fake and s.pred_label in _NON_AUTHENTIC_LABELS)
    fn_dec = sum(1 for s in decided if s.gt_is_fake and s.pred_label is VerdictLabel.AUTHENTIC)
    tn_dec = sum(1 for s in decided if not s.gt_is_fake and s.pred_label is VerdictLabel.AUTHENTIC)

    # Mode 1: Abstentions excluded
    prec_excl = _safe_div(tp, tp + fp)
    rec_excl = _safe_div(tp, tp + fn_dec)
    fa_excl = _safe_div(fp, fp + tn_dec)

    # Mode 2: Abstentions counted as misses (abstained fake -> FN; abstained auth -> not TN)
    prec_incl = _safe_div(tp, tp + fp)
    rec_incl = _safe_div(tp, n_fake)
    fa_incl = _safe_div(fp + n_unc_auth, n_auth)

    return GroupMetrics(
        name=name,
        n_total=n_total,
        n_fake=n_fake,
        n_authentic=n_auth,
        n_uncertain=n_unc,
        n_uncertain_fake=n_unc_fake,
        n_uncertain_auth=n_unc_auth,
        n_decided=len(decided),
        precision_excl=prec_excl,
        recall_excl=rec_excl,
        false_alarm_excl=fa_excl,
        precision_incl=prec_incl,
        recall_incl=rec_incl,
        false_alarm_incl=fa_incl,
    )


def compute_calibration_table(
    samples: Sequence[EvaluatedSample],
    *,
    n_bins: int = 5,
) -> tuple[list[CalibrationBin], float | None, float | None]:
    decided = [s for s in samples if not (s.abstained or s.pred_label is VerdictLabel.UNCERTAIN)]
    if not decided:
        bins = [
            CalibrationBin(
                label=f"[{i / n_bins:.1f}, {(i + 1) / n_bins:.1f}{']' if i == n_bins - 1 else ')'}",
                low=i / n_bins,
                high=(i + 1) / n_bins,
                count=0,
                mean_confidence=None,
                empirical_accuracy=None,
            )
            for i in range(n_bins)
        ]
        return bins, None, None

    confs = np.array([s.pred_confidence for s in decided], dtype=np.float64)
    correct = np.array(
        [
            1.0
            if (
                (s.gt_is_fake and s.pred_label in _NON_AUTHENTIC_LABELS)
                or (not s.gt_is_fake and s.pred_label is VerdictLabel.AUTHENTIC)
            )
            else 0.0
            for s in decided
        ],
        dtype=np.float64,
    )
    p_fake = np.array([s.p_non_authentic for s in decided], dtype=np.float64)
    y_fake = np.array([1.0 if s.gt_is_fake else 0.0 for s in decided], dtype=np.float64)

    bins: list[CalibrationBin] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
            lbl = f"[{lo:.1f}, {hi:.1f}]"
        else:
            mask = (confs >= lo) & (confs < hi)
            lbl = f"[{lo:.1f}, {hi:.1f})"
        cnt = int(np.sum(mask))
        bins.append(
            CalibrationBin(
                label=lbl,
                low=lo,
                high=hi,
                count=cnt,
                mean_confidence=float(np.mean(confs[mask])) if cnt > 0 else None,
                empirical_accuracy=float(np.mean(correct[mask])) if cnt > 0 else None,
            )
        )

    return (
        bins,
        expected_calibration_error(confs, correct, n_bins=n_bins),
        brier_score(p_fake, y_fake),
    )


def evaluate_campaigns(
    gt_by_post: Mapping[str, GroundTruth],
    alerts: Sequence[CampaignAlert],
) -> CampaignEvalMetrics:
    planted_ids = {gt.campaign_id for gt in gt_by_post.values() if gt.campaign_id}
    matched_planted: set[str] = set()
    false_positives = 0

    for alert in alerts:
        cids_in_alert = {
            gt_by_post[pid].campaign_id
            for pid in alert.post_ids
            if pid in gt_by_post and gt_by_post[pid].campaign_id
        }
        if cids_in_alert:
            matched_planted.update(cids_in_alert)
        else:
            false_positives += 1

    return CampaignEvalMetrics(
        planted_campaigns=len(planted_ids),
        detected_alerts=len(alerts),
        matched_planted_campaigns=len(matched_planted),
        campaign_recall=_safe_div(len(matched_planted), len(planted_ids)),
        false_positive_alerts=false_positives,
    )


def evaluate_from_records(
    *,
    posts: Sequence[Post],
    ground_truth: Mapping[str, GroundTruth],
    logs: Sequence[AgentLog],
    verdicts: Mapping[str, Verdict],
    alerts: Sequence[CampaignAlert],
    tool_weights: ActiveToolWeights,
    calibration: CalibrationParams,
    settings: Settings,
    held_out_generator: str | None = None,
) -> EvaluationReport:
    """Pure in-memory evaluation from fetched MongoDB documents."""
    logs_by_post: dict[str, list[AgentLog]] = {}
    for row in logs:
        logs_by_post.setdefault(row.post_id, []).append(row)

    eval_settings = settings.model_copy(update={"self_check_enabled": False})
    samples: list[EvaluatedSample] = []
    fragile_count = 0

    for post in posts:
        gt = ground_truth.get(post.post_id)
        if gt is None:
            continue

        stored_verdict = verdicts.get(post.post_id)
        if stored_verdict is not None and stored_verdict.fragile:
            fragile_count += 1

        # Reconstruct logged forensic tool_results (never reading stored human overrides)
        tool_results: dict[str, ToolResult] = {}
        skipped_tools: dict[str, str] = {}
        cap_dropped: list[str] = []
        for entry in sorted(logs_by_post.get(post.post_id, []), key=lambda r: r.step_sequence):
            if entry.tool_name not in _FORENSIC_TOOLS:
                continue
            out = entry.tool_output or {}
            if out.get("skipped") is True:
                skipped_tools[entry.tool_name] = str(out.get("reason") or "skipped")
                if out.get("dropped_by_cap") is True:
                    cap_dropped.append(entry.tool_name)
            elif "score" in out and "reliability" in out:
                tool_results[entry.tool_name] = ToolResult(
                    score=float(out["score"]),
                    finding=str(out.get("finding") or ""),
                    reliability=float(out["reliability"]),
                    details=dict(out.get("details") or {}),
                )

        if tool_results or skipped_tools:
            verdict_res, analysis = decide_verdict(
                post,
                tool_results,
                skipped_tools=skipped_tools,
                cap_dropped_tools=cap_dropped,
                tool_weights=tool_weights,
                calibration=calibration,
                settings=eval_settings,
            )
            pred_label = verdict_res.label
            pred_conf = verdict_res.confidence
            p_non_auth = analysis.p_non_authentic
            abstained = verdict_res.abstained
        elif stored_verdict is not None:
            pred_label = stored_verdict.label
            pred_conf = stored_verdict.confidence
            p_non_auth = (
                stored_verdict.confidence
                if stored_verdict.label in _NON_AUTHENTIC_LABELS
                else 1.0 - stored_verdict.confidence
            )
            abstained = stored_verdict.abstained
        else:
            # Post was TRIAGED_SAFE without orchestrator investigation -> treat as AUTHENTIC
            pred_label = VerdictLabel.AUTHENTIC
            pred_conf = 1.0 - (post.triage_score or 0.0)
            p_non_auth = post.triage_score or 0.0
            abstained = False

        samples.append(
            EvaluatedSample(
                post_id=post.post_id,
                gt_is_fake=gt.is_fake,
                gt_label=gt.label,
                gt_fake_type=gt.fake_type,
                gt_campaign_id=gt.campaign_id,
                gt_generator=gt.generator,
                gt_split=gt.split,
                pred_label=pred_label,
                pred_confidence=pred_conf,
                p_non_authentic=p_non_auth,
                abstained=abstained,
                stored_fragile=bool(stored_verdict and stored_verdict.fragile),
            )
        )

    if held_out_generator is not None:
        gen_samples = [s for s in samples if s.gt_generator == held_out_generator]
        if not gen_samples:
            raise ValueError(
                f"Requested --held-out-generator '{held_out_generator}' was not found in "
                "ground_truth (0 matching rows)."
            )
        held_out_metrics: GroupMetrics | None = compute_group_metrics(
            f"generator={held_out_generator}", gen_samples
        )
    else:
        held_out_metrics = None

    headline = compute_group_metrics("All Evaluated Posts", samples)

    per_fake_type: list[GroupMetrics] = []
    for ft in ("ai_generated", "manipulated", "misleading_context"):
        ft_samples = [s for s in samples if s.gt_is_fake and s.gt_fake_type == ft]
        if ft_samples:
            per_fake_type.append(compute_group_metrics(ft, ft_samples))

    splits: list[GroupMetrics] = []
    for sp in ("dev", "test"):
        sp_samples = [s for s in samples if s.gt_split == sp]
        if sp_samples:
            splits.append(compute_group_metrics(f"split={sp}", sp_samples))

    cal_bins, ece, brier = compute_calibration_table(samples)
    camp_metrics = evaluate_campaigns(ground_truth, alerts)

    warnings: list[str] = []
    if len(samples) < MIN_TRUST_TOTAL:
        warnings.append(
            f"Small sample size (n={len(samples)} < {MIN_TRUST_TOTAL}): metrics are noisy and not statistically reliable."
        )
    if headline.n_fake < MIN_TRUST_CLASS:
        warnings.append(
            f"Small fake sample count (n_fake={headline.n_fake} < {MIN_TRUST_CLASS})."
        )
    if headline.n_authentic < MIN_TRUST_CLASS:
        warnings.append(
            f"Small authentic sample count (n_auth={headline.n_authentic} < {MIN_TRUST_CLASS})."
        )

    pinned_ver = (
        max(tool_weights.versions.values()) if tool_weights.versions else 1
    )

    notes = [
        "Evaluation re-scores from logged forensic tool results using the pinned tool_weights version; "
        "perturbation self-check penalties and campaign evidence are NOT included in headline numbers.",
    ]
    if held_out_generator is None:
        notes.append("Held-out generator evaluation: not run (no --held-out-generator specified).")

    return EvaluationReport(
        llm_provider=settings.llm_provider,
        classifier_provider=settings.classifier_provider,
        weights_version=pinned_ver,
        weights={k: round(float(v), 4) for k, v in sorted(tool_weights.weights.items())},
        calibration_path=str(settings.calibration_path),
        calibration_version=calibration.version,
        calibration_fitted=calibration.fitted,
        total_samples=len(samples),
        fragile_count=fragile_count,
        small_sample_warnings=warnings,
        headline=headline,
        per_fake_type=per_fake_type,
        splits=splits,
        held_out_generator_requested=held_out_generator,
        held_out_generator_metrics=held_out_metrics,
        calibration_bins=cal_bins,
        ece=ece,
        brier=brier,
        campaign_metrics=camp_metrics,
        notes=notes,
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def format_report_markdown(report: EvaluationReport) -> str:
    lines: list[str] = []
    lines.append("# Xpose Evaluation Report")
    lines.append("")
    lines.append(f"- **LLM Provider:** `{report.llm_provider}`")
    lines.append(f"- **Classifier Provider:** `{report.classifier_provider}`")
    lines.append(f"- **Pinned Tool Weights:** `v{report.weights_version}` `{report.weights}`")
    lines.append(
        f"- **Calibration:** `{report.calibration_version}` "
        f"(fitted={report.calibration_fitted}, path=`{report.calibration_path}`)"
    )
    lines.append(f"- **Total Evaluated Posts:** `n={report.total_samples}`")
    lines.append(f"- **Verdicts Marked Fragile (stored):** `n={report.fragile_count}`")
    lines.append("")

    if report.classifier_provider == "mock":
        lines.append(
            "> **WARNING (MOCK CLASSIFIER):** `CLASSIFIER_PROVIDER=mock` is an offline heuristic stub. "
            "Accuracy numbers in this report do NOT measure real deepfake or AI-image detection quality."
        )
        lines.append("")

    for warn in report.small_sample_warnings:
        lines.append(f"> **SMALL-SAMPLE WARNING:** {warn}")
    if report.small_sample_warnings:
        lines.append("")

    for note in report.notes:
        lines.append(f"- *Note:* {note}")
    lines.append("")

    def _add_metrics_table(title: str, rows: Sequence[GroupMetrics]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Group | Samples | UNCERTAIN (Own Col) | Precision (Excl. UNCERTAIN) | "
            "Recall (Excl. UNCERTAIN) | False Alarm (Excl. UNCERTAIN) | "
            "Precision (Abst=Miss) | Recall (Abst=Miss) | False Alarm (Abst=Miss) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in rows:
            unc_str = f"{g.n_uncertain} ({_fmt_pct(_safe_div(g.n_uncertain, g.n_total))}, n={g.n_total})"
            lines.append(
                f"| {g.name} | n={g.n_total} (fake={g.n_fake}, auth={g.n_authentic}) | {unc_str} | "
                f"{_fmt_pct(g.precision_excl)} (n={g.n_decided}) | "
                f"{_fmt_pct(g.recall_excl)} (n={g.n_fake - g.n_uncertain_fake}) | "
                f"{_fmt_pct(g.false_alarm_excl)} (n={g.n_authentic - g.n_uncertain_auth}) | "
                f"{_fmt_pct(g.precision_incl)} (n={g.n_total}) | "
                f"{_fmt_pct(g.recall_incl)} (n={g.n_fake}) | "
                f"{_fmt_pct(g.false_alarm_incl)} (n={g.n_authentic}) |"
            )
        lines.append("")

    _add_metrics_table("Headline Binary Detection (Non-Authentic vs. Authentic)", [report.headline])

    if report.per_fake_type:
        _add_metrics_table("Per-Fake-Type Breakdown", report.per_fake_type)

    if report.splits:
        _add_metrics_table("Dev vs. Test Split Breakdown", report.splits)

    if report.held_out_generator_metrics is not None:
        _add_metrics_table(
            f"Held-Out Generator ({report.held_out_generator_requested})",
            [report.held_out_generator_metrics],
        )

    lines.append("## Campaign Detection (Eval-Only Ground Truth vs. Alerts)")
    lines.append("")
    cm = report.campaign_metrics
    lines.append(
        f"- **Planted Campaigns:** `n={cm.planted_campaigns}` | "
        f"**Detected Alerts:** `n={cm.detected_alerts}` | "
        f"**Matched Planted:** `n={cm.matched_planted_campaigns}` | "
        f"**Campaign Recall:** `{_fmt_pct(cm.campaign_recall)} (n={cm.planted_campaigns})` | "
        f"**False-Positive Alerts:** `n={cm.false_positive_alerts}`"
    )
    lines.append("")

    lines.append("## Confidence Calibration Table (Decided Predictions)")
    lines.append("")
    lines.append(
        f"- **ECE:** `{report.ece:.4f}` | **Brier Score:** `{report.brier:.4f}` "
        f"(n={report.headline.n_decided})"
        if report.ece is not None and report.brier is not None
        else "- Insufficient decided predictions for calibration metrics (n=0)."
    )
    lines.append("")
    lines.append("| Confidence Bin | Count | Mean Confidence | Empirical Accuracy |")
    lines.append("|---|---:|---:|---:|")
    for b in report.calibration_bins:
        lines.append(
            f"| {b.label} | n={b.count} | {_fmt_pct(b.mean_confidence)} | {_fmt_pct(b.empirical_accuracy)} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_evaluation(
    *,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
    weights_version: int | None = None,
    held_out_generator: str | None = None,
) -> EvaluationReport:
    s = settings or get_settings()
    target_db = db if db is not None else appdb.get_db(s)
    pinned_ver = weights_version if weights_version is not None else (s.tool_weights_version or 1)

    tw = await load_active_tool_weights(target_db, version=pinned_ver, settings=s)
    cal = load_calibration(s.calibration_path)

    raw_posts = await target_db[Collections.POSTS].find({}, {"_id": 0}).to_list(length=None)
    raw_gt = await target_db[GROUND_TRUTH_COLLECTION].find({}, {"_id": 0}).to_list(length=None)
    raw_logs = await target_db[Collections.AGENT_LOGS].find({}, {"_id": 0}).to_list(length=None)
    raw_verdicts = await target_db[Collections.VERDICTS].find({}, {"_id": 0}).to_list(length=None)
    raw_campaigns = await target_db[Collections.CAMPAIGNS].find({}, {"_id": 0}).to_list(length=None)

    posts = [Post.model_validate(d) for d in raw_posts]
    gt_by_post = {d["post_id"]: GroundTruth.model_validate(d) for d in raw_gt}
    logs = [AgentLog.model_validate(d) for d in raw_logs]
    verdicts = {d["post_id"]: Verdict.model_validate(d) for d in raw_verdicts}
    alerts = [CampaignAlert.model_validate(d) for d in raw_campaigns]

    return evaluate_from_records(
        posts=posts,
        ground_truth=gt_by_post,
        logs=logs,
        verdicts=verdicts,
        alerts=alerts,
        tool_weights=tw,
        calibration=cal,
        settings=s,
        held_out_generator=held_out_generator,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Xpose agent against ground_truth.")
    parser.add_argument(
        "--weights-version",
        type=int,
        default=None,
        help="Pin a specific tool_weights version (defaults to TOOL_WEIGHTS_VERSION or 1).",
    )
    parser.add_argument(
        "--held-out-generator",
        type=str,
        default=None,
        help="Evaluate a held-out generator separately (errors if absent).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the Markdown report.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to write the machine-readable JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    async def _run() -> EvaluationReport:
        try:
            return await run_evaluation(
                weights_version=args.weights_version,
                held_out_generator=args.held_out_generator,
            )
        finally:
            await appdb.close()

    try:
        report = asyncio.run(_run())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    md = format_report_markdown(report)
    print(md)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

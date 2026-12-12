from __future__ import annotations

import pytest

from app.models import VerdictLabel
from app.verdict import load_calibration
from eval.fit_calibration import (
    CalibrationSample,
    filter_strict_dev_ground_truth,
    fit_platt_parameters,
    write_calibration_file,
)
from eval.schemas import GroundTruth


def test_never_uses_held_out_test_split():
    gt_map = {
        "d1": GroundTruth(post_id="d1", label=VerdictLabel.AUTHENTIC, is_fake=False, split="dev"),
        "t1": GroundTruth(
            post_id="t1",
            label=VerdictLabel.AI_GENERATED,
            fake_type="ai_generated",
            is_fake=True,
            split="test",
        ),
        "u1": GroundTruth(post_id="u1", label=VerdictLabel.AUTHENTIC, is_fake=False, split=None),
    }

    dev_only = filter_strict_dev_ground_truth(gt_map, split="dev")
    assert set(dev_only) == {"d1"}

    with pytest.raises(ValueError, match="strictly restricted to split='dev'"):
        filter_strict_dev_ground_truth(gt_map, split="test")
    with pytest.raises(ValueError, match="strictly restricted to split='dev'"):
        filter_strict_dev_ground_truth(gt_map, split="all")


def test_falls_back_to_defaults_with_clear_message_on_small_or_single_class_dev_split():
    # 1. Too small dev split (n = 4 < 10)
    small = [
        CalibrationSample("a1", penalized_logit=-1.2, has_directional_evidence=True, is_fake=False),
        CalibrationSample("a2", penalized_logit=-0.9, has_directional_evidence=True, is_fake=False),
        CalibrationSample("f1", penalized_logit=1.4, has_directional_evidence=True, is_fake=True),
        CalibrationSample("f2", penalized_logit=1.1, has_directional_evidence=True, is_fake=True),
    ]
    rep_small = fit_platt_parameters(small, min_samples=10)
    assert rep_small.params.fitted is False
    assert rep_small.params.slope == 1.0 and rep_small.params.intercept == 0.0
    assert "FALLBACK TO DEFAULTS" in rep_small.message
    assert "too small" in rep_small.message

    # 2. Single-class dev split (12 fakes, 0 authentic)
    single_class = [
        CalibrationSample(f"f{i}", penalized_logit=1.1, has_directional_evidence=True, is_fake=True)
        for i in range(12)
    ]
    rep_one = fit_platt_parameters(single_class, min_samples=10)
    assert rep_one.params.fitted is False
    assert rep_one.params.slope == 1.0 and rep_one.params.intercept == 0.0
    assert "FALLBACK TO DEFAULTS" in rep_one.message
    assert "only one class" in rep_one.message


def test_fits_platt_scaling_on_sufficient_dev_split_and_roundtrips_json(tmp_path):
    # Create 20 dev samples whose raw logits are slightly under-confident (true slope > 1)
    samples: list[CalibrationSample] = []
    for i in range(10):
        samples.append(
            CalibrationSample(
                f"auth_{i}",
                penalized_logit=-0.8 - 0.1 * (i % 4),
                has_directional_evidence=True,
                is_fake=False,
            )
        )
        samples.append(
            CalibrationSample(
                f"fake_{i}",
                penalized_logit=0.9 + 0.12 * (i % 4),
                has_directional_evidence=True,
                is_fake=True,
            )
        )

    rep = fit_platt_parameters(samples, min_samples=10)
    assert rep.params.fitted is True
    assert rep.params.slope > 1.0
    assert rep.brier_after is not None and rep.brier_before is not None
    assert rep.brier_after <= rep.brier_before
    assert "FITTED Platt calibration on dev split" in rep.message

    out = write_calibration_file(rep.params, tmp_path / "calibration.json")
    loaded = load_calibration(out)
    assert loaded.fitted is True
    assert loaded.slope == pytest.approx(rep.params.slope)
    assert loaded.intercept == pytest.approx(rep.params.intercept)

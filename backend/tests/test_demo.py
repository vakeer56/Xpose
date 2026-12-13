"""Tests for Phase 8: one-command demo script (scripts/demo.py)."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts.demo import (
    _terminate_procs,
    main as demo_main,
    prepare_smoke_test_data_dir,
    prepare_user_data_dir,
)


def test_prepare_user_data_dir_refuses_missing_and_empty_manifest(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    # Missing manifest.csv
    with pytest.raises(ValueError, match="No manifest rows found"):
        prepare_user_data_dir(src, dst)

    # Header-only empty manifest.csv
    (src / "manifest.csv").write_text(
        "file,media_type,platform_type,caption,is_fake,fake_type,campaign_id,generator,split\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No manifest rows found"):
        prepare_user_data_dir(src, dst)


def test_demo_cli_refuses_empty_manifest_without_smoke_test(tmp_path: Path, capsys):
    src = tmp_path / "empty_data"
    src.mkdir()
    (src / "manifest.csv").write_text(
        "file,media_type,platform_type,caption,is_fake,fake_type,campaign_id,generator,split\n",
        encoding="utf-8",
    )
    rc = demo_main(["--source-data", str(src), "--data-dir", str(tmp_path / "out")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--smoke-test" in err


def test_prepare_user_data_dir_copies_manifest_optional_files_and_media(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "authentic").mkdir(parents=True)
    media = src / "authentic" / "sample.jpg"
    media.write_bytes(b"\xff\xd8\xff\xd9")

    (src / "trusted_facts.json").write_text(json.dumps({"facts": []}), encoding="utf-8")
    (src / "calibration.json").write_text(json.dumps({"a": 1.0, "b": 0.0}), encoding="utf-8")

    with (src / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "media_type", "platform_type", "caption", "is_fake", "fake_type", "campaign_id", "generator", "split"])
        w.writerow(["authentic/sample.jpg", "image", "social", "Hello", "false", "", "", "", "dev"])

    manifest_out = prepare_user_data_dir(src, dst)
    assert manifest_out.is_file()
    assert (dst / "feed").is_dir()
    assert (dst / "trusted_facts.json").is_file()
    assert (dst / "calibration.json").is_file()
    assert (dst / "authentic" / "sample.jpg").read_bytes() == b"\xff\xd8\xff\xd9"


def test_prepare_smoke_test_data_dir_generates_fixtures(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "smoke_dst"
    src.mkdir()
    manifest_out = prepare_smoke_test_data_dir(dst, src)
    assert manifest_out.is_file()
    with manifest_out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 15
    for row in rows:
        if row["file"]:
            assert (dst / row["file"]).is_file()


def test_terminate_procs_cleans_up_running_and_stuck_children():
    alive = MagicMock()
    alive.poll.return_value = None
    alive.wait.return_value = 0

    stuck = MagicMock()
    stuck.poll.return_value = None
    stuck.wait.side_effect = subprocess.TimeoutExpired(cmd="x", timeout=5)

    done = MagicMock()
    done.poll.return_value = 0

    _terminate_procs([alive, stuck, done])

    alive.terminate.assert_called_once()
    alive.kill.assert_not_called()
    stuck.terminate.assert_called_once()
    stuck.kill.assert_called_once()
    done.terminate.assert_not_called()

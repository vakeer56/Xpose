import csv
from pathlib import Path

import pytest

from app.models import MediaType, PlatformType, VerdictLabel
from scripts.validate_manifest import main as validate_main
from simulator.manifest import ManifestError, load_manifest, validate_manifest
from tests.fixtures.placeholders import HEADER, build_demo, write_png


@pytest.fixture
def demo(tmp_path) -> Path:
    return build_demo(tmp_path)


def write_manifest(tmp_path: Path, rows: list[dict], header=HEADER) -> Path:
    write_png(tmp_path / "a.png", (1, 2, 3))
    p = tmp_path / "manifest.csv"
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p


def row(**kw) -> dict:
    base = dict(file="a.png", media_type="image", platform_type="social", caption="c",
                is_fake="false", fake_type="", campaign_id="", generator="", split="")
    base.update(kw)
    return base


def errors_for(tmp_path, **kw) -> list[str]:
    return validate_manifest(write_manifest(tmp_path, [row(**kw)])).errors


def test_demo_manifest_is_valid(demo):
    rep = validate_manifest(demo)
    assert rep.ok, rep.errors
    assert len(rep.rows) == 15
    labels = {r.label for r in rep.rows}
    assert labels == set(VerdictLabel) - {VerdictLabel.UNCERTAIN}
    text = [r for r in rep.rows if r.media_type is MediaType.TEXT][0]
    assert text.path is None
    assert all(r.path.is_absolute() for r in rep.rows if r.path)


def test_valid_minimal_row(tmp_path):
    assert errors_for(tmp_path) == []
    assert errors_for(tmp_path, is_fake="TRUE", fake_type="ai_generated",
                      generator="sd-xl", split="dev", campaign_id="c1") == []


@pytest.mark.parametrize("kw, needle", [
    (dict(file="missing.png"), "file not found"),
    (dict(file="a.mp4"), "extension"),
    (dict(media_type="audio"), "media_type"),
    (dict(platform_type="email"), "platform_type"),
    (dict(platform_type="video"), "does not fit"),
    (dict(is_fake="maybe"), "is_fake"),
    (dict(is_fake="true"), "requires a fake_type"),
    (dict(fake_type="ai_generated"), "authentic rows must have an empty fake_type"),
    (dict(is_fake="true", fake_type="deepfake"), "fake_type"),
    (dict(is_fake="true", fake_type="misleading_context", caption=""), "caption"),
    (dict(campaign_id="c1"), "campaign_id is only allowed on fake rows"),
    (dict(generator="sd"), "generator is only allowed"),
    (dict(is_fake="true", fake_type="misleading_context", generator="sd"), "generator"),
    (dict(split="train"), "split"),
    (dict(media_type="text", file="a.png"), "text posts must have an empty file"),
    (dict(media_type="text", file="", caption=""), "text posts require a caption"),
    (dict(file=""), "file is required"),
])
def test_row_errors(tmp_path, kw, needle):
    errs = errors_for(tmp_path, **kw)
    assert any(needle in e for e in errs), errs
    assert all(e.startswith("line 2:") for e in errs)


def test_empty_file_is_error(tmp_path):
    p = write_manifest(tmp_path, [row(file="empty.png")])
    (tmp_path / "empty.png").write_bytes(b"")
    assert any("file is empty" in e for e in validate_manifest(p).errors)


def test_missing_columns_and_optional_columns(tmp_path):
    p = write_manifest(tmp_path, [], header=["file", "media_type"])
    assert "missing required columns" in validate_manifest(p).errors[0]
    # generator/split are optional
    hdr = HEADER[:7]
    p = write_manifest(tmp_path, [{k: v for k, v in row().items() if k in hdr}], header=hdr)
    rep = validate_manifest(p)
    assert rep.ok and rep.rows[0].split is None and rep.rows[0].generator is None


def test_load_manifest_raises(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(write_manifest(tmp_path, [row(file="nope.png")]))
    assert load_manifest(write_manifest(tmp_path, [row()]))[0].platform_type is PlatformType.SOCIAL


def test_validate_script_exit_codes(demo, tmp_path, capsys):
    assert validate_main(["--manifest", str(demo)]) == 0
    bad = write_manifest(tmp_path / "bad", [row(file="nope.png")])
    assert validate_main(["--manifest", str(bad)]) == 1
    assert "file not found" in capsys.readouterr().out

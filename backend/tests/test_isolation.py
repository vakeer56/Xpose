"""Hard rule: agent code (app/, including verdict.py) must never read ground-truth labels."""

from __future__ import annotations

import ast
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
FORBIDDEN = (
    "ground_truth",
    "groundtruth",
    "eval.schemas",
    "eval.fit_calibration",
    "eval.tune_triage",
    "from eval",
    "import eval",
    "from simulator",
    "import simulator",
    "manifest.csv",
    "is_fake",
    "fake_type",
    "campaign_id",
)
FORBIDDEN_TOP_MODULES = frozenset({"eval", "simulator", "scripts"})


def test_app_never_references_ground_truth():
    py_files = list(APP_DIR.rglob("*.py"))
    assert (APP_DIR / "verdict.py") in py_files
    assert (APP_DIR / "campaign.py") in py_files
    assert (APP_DIR / "api.py") in py_files
    assert (APP_DIR / "reviews.py") in py_files

    offenders = [
        f"{path.relative_to(APP_DIR)}: {token}"
        for path in py_files
        for token in FORBIDDEN
        if token in path.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, offenders


def test_verdict_and_all_app_modules_have_zero_eval_or_simulator_ast_imports():
    verdict_path = APP_DIR / "verdict.py"
    verdict_src = verdict_path.read_text(encoding="utf-8")
    # Ensure verdict.py is the real implementation, not a 3-line placeholder
    assert "decide_verdict" in verdict_src and "decide_and_save" in verdict_src

    bad_imports: list[str] = []
    for path in APP_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_TOP_MODULES:
                        bad_imports.append(f"{path.relative_to(APP_DIR)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_TOP_MODULES:
                    bad_imports.append(f"{path.relative_to(APP_DIR)}: from {node.module}")
    assert not bad_imports, bad_imports


def test_scripts_and_demo_never_read_ground_truth():
    """Only eval/ may read ground_truth; scripts/ (including demo.py) must not."""
    py_files = list(SCRIPTS_DIR.rglob("*.py"))
    assert (SCRIPTS_DIR / "demo.py") in py_files

    gt_tokens = ("ground_truth", "groundtruth", "eval.schemas")
    offenders = [
        f"{path.relative_to(SCRIPTS_DIR)}: {token}"
        for path in py_files
        for token in gt_tokens
        if token in path.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, offenders

    bad_imports: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "eval.schemas":
                bad_imports.append(f"{path.relative_to(SCRIPTS_DIR)}: from {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "eval.schemas":
                        bad_imports.append(f"{path.relative_to(SCRIPTS_DIR)}: import {alias.name}")
    assert not bad_imports, bad_imports

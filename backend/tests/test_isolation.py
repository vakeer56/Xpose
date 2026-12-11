"""Hard rule: agent code (app/) must never read ground-truth labels."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
FORBIDDEN = ("ground_truth", "groundtruth", "eval.schemas", "from eval", "import eval",
             "from simulator", "import simulator",
             "manifest.csv")


def test_app_never_references_ground_truth():
    offenders = [
        f"{path.relative_to(APP_DIR)}: {token}"
        for path in APP_DIR.rglob("*.py")
        for token in FORBIDDEN
        if token in path.read_text().lower()
    ]
    assert not offenders, offenders

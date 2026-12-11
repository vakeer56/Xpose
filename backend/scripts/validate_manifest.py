"""Validate data/manifest.csv and check every referenced file exists.

Usage (from backend/):  uv run python -m scripts.validate_manifest [--manifest PATH]
Exit code 0 = valid, 1 = errors found.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from simulator.config import get_sim_settings
from simulator.manifest import validate_manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=get_sim_settings().sim_manifest)
    args = ap.parse_args(argv)

    report = validate_manifest(args.manifest)
    for w in report.warnings:
        print(f"WARNING: {w}")
    for e in report.errors:
        print(f"ERROR:   {e}")

    rows = report.rows
    labels = Counter(r.label.value for r in rows)
    campaigns = Counter(r.campaign_id for r in rows if r.campaign_id)
    print(
        f"\n{args.manifest}: {len(rows)} valid rows, {len(report.errors)} errors, "
        f"{len(report.warnings)} warnings"
    )
    if rows:
        print("  labels:   ", dict(labels))
        print("  media:    ", dict(Counter(r.media_type.value for r in rows)))
        print("  platforms:", dict(Counter(r.platform_type.value for r in rows)))
        print("  campaigns:", dict(campaigns) or "none")
    print("OK" if report.ok else "INVALID")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

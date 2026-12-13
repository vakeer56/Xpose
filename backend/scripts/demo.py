"""One-command end-to-end Xpose demo runner.

Copies user-supplied media + ``manifest.csv`` into a fresh ``--data-dir`` (or generates
synthetic placeholder fixtures ONLY when ``--smoke-test`` is explicitly passed), resets the
demo MongoDB database, starts the FastAPI backend + Vite dashboard + feed simulator,
waits for all posts to finish processing, and generates the pinned-weights evaluation report.

Usage (from backend/):
    uv run python -m scripts.demo [--source-data ../data] [--data-dir /tmp/xpose_demo]
    uv run python -m scripts.demo --smoke-test --no-serve
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from pymongo import AsyncMongoClient

from app.config import REPO_ROOT, Settings
from app.db import Collections, ensure_indexes, seed_default_tool_weights
from app.models import PipelineStatus
from eval.evaluate import format_report_markdown, run_evaluation
from simulator.manifest import load_manifest
from simulator.run import reset as reset_sim_data

BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"


def _has_manifest_rows(manifest_path: Path) -> bool:
    if not manifest_path.is_file():
        return False
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return any(True for _ in reader)


def prepare_user_data_dir(source_data: Path, target_data: Path) -> Path:
    """Validate and copy user-supplied manifest, media, and trusted_facts into ``target_data``."""
    src_manifest = source_data / "manifest.csv"
    if not _has_manifest_rows(src_manifest):
        raise ValueError(
            f"No manifest rows found at {src_manifest}. "
            "Supply your own media + data/manifest.csv, or pass --smoke-test explicitly "
            "to run with synthetic placeholder fixtures."
        )

    rows = load_manifest(src_manifest)
    if target_data.exists():
        shutil.rmtree(target_data)
    target_data.mkdir(parents=True, exist_ok=True)
    (target_data / "feed").mkdir(parents=True, exist_ok=True)

    shutil.copy2(src_manifest, target_data / "manifest.csv")
    for optional_name in ("trusted_facts.json", "calibration.json"):
        src_opt = source_data / optional_name
        if src_opt.is_file():
            shutil.copy2(src_opt, target_data / optional_name)

    for row in rows:
        if row.path is not None and row.file:
            dest_file = (target_data / row.file).resolve()
            if not dest_file.is_relative_to(target_data.resolve()):
                raise ValueError(f"Unsafe manifest file path outside source dir: {row.file}")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row.path, dest_file)

    return target_data / "manifest.csv"


def prepare_smoke_test_data_dir(target_data: Path, source_data: Path) -> Path:
    """Create a fresh data directory with synthetic placeholder fixtures (smoke-test only)."""
    from tests.fixtures.placeholders import build_demo

    if target_data.exists():
        shutil.rmtree(target_data)
    target_data.mkdir(parents=True, exist_ok=True)
    (target_data / "feed").mkdir(parents=True, exist_ok=True)

    for optional_name in ("trusted_facts.json", "calibration.json"):
        src_opt = source_data / optional_name
        if src_opt.is_file():
            shutil.copy2(src_opt, target_data / optional_name)

    return build_demo(target_data)


async def _reset_demo_db(mongo_uri: str, mongo_db: str, feed_dir: Path) -> None:
    client = AsyncMongoClient(mongo_uri, serverSelectionTimeoutMS=2000, tz_aware=True)
    try:
        await client.admin.command("ping")
        await client.drop_database(mongo_db)
        db = client[mongo_db]
        await ensure_indexes(db)
        await seed_default_tool_weights(db)
        await reset_sim_data(db, feed_dir)
    finally:
        await client.close()


async def _wait_for_pipeline_completion(
    mongo_uri: str,
    mongo_db: str,
    *,
    timeout_s: float = 90.0,
) -> int:
    client = AsyncMongoClient(mongo_uri, serverSelectionTimeoutMS=2000, tz_aware=True)
    terminal = {PipelineStatus.COMPLETED.value, PipelineStatus.TRIAGED_SAFE.value}
    deadline = time.monotonic() + timeout_s
    try:
        db = client[mongo_db]
        while time.monotonic() < deadline:
            total = await db[Collections.POSTS].count_documents({})
            done = await db[Collections.POSTS].count_documents(
                {"pipeline_status": {"$in": list(terminal)}}
            )
            if total > 0 and done == total:
                return total
            await asyncio.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for pipeline completion after {timeout_s:.1f}s")
    finally:
        await client.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_dir = REPO_ROOT / "data" / f"demo_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    parser = argparse.ArgumentParser(description="One-command end-to-end Xpose demo.")
    parser.add_argument("--source-data", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--data-dir", type=Path, default=default_dir)
    parser.add_argument("--mongo-uri", type=str, default="mongodb://localhost:27017")
    parser.add_argument("--mongo-db", type=str, default="xpose_demo")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--burst", type=float, default=0.5)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=5173)
    parser.add_argument("--weights-version", type=int, default=1)
    parser.add_argument("--held-out-generator", type=str, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate synthetic placeholder fixtures instead of requiring user-supplied data.",
    )
    parser.add_argument(
        "--no-serve",
        action="store_true",
        help="Exit immediately after generating the evaluation report (do not hold servers open).",
    )
    return parser.parse_args(argv)


def _terminate_procs(procs: list[subprocess.Popen[bytes]]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    source_data = args.source_data.resolve()
    target_data = args.data_dir.resolve()

    if args.smoke_test:
        print(
            "\n" + "=" * 72 + "\n"
            "WARNING: --smoke-test mode uses synthetic placeholder fixtures.\n"
            "Evaluation metrics generated in smoke-test mode are MEANINGLESS.\n"
            + "=" * 72 + "\n",
            file=sys.stderr,
        )
        manifest_path = prepare_smoke_test_data_dir(target_data, source_data)
    else:
        try:
            manifest_path = prepare_user_data_dir(source_data, target_data)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    feed_dir = target_data / "feed"
    trusted_facts = target_data / "trusted_facts.json"
    cal_path = target_data / "calibration.json"

    asyncio.run(_reset_demo_db(args.mongo_uri, args.mongo_db, feed_dir))

    env = os.environ.copy()
    env.update(
        {
            "MONGO_URI": args.mongo_uri,
            "MONGO_DB": args.mongo_db,
            "DATA_DIR": str(target_data),
            "SIM_MANIFEST": str(manifest_path),
            "SIM_FEED_DIR": str(feed_dir),
            "LLM_PROVIDER": env.get("LLM_PROVIDER", "mock"),
            "CLASSIFIER_PROVIDER": env.get("CLASSIFIER_PROVIDER", "mock"),
            "TOOL_WEIGHTS_VERSION": str(args.weights_version),
            "WATCHER_POLL_INTERVAL_S": "0.4",
            "ORCHESTRATOR_POLL_INTERVAL_S": "0.4",
            "CORS_ORIGINS": f'["http://localhost:{args.ui_port}","http://127.0.0.1:{args.ui_port}"]',
            "VITE_BACKEND_PROXY_TARGET": f"http://127.0.0.1:{args.api_port}",
        }
    )
    if trusted_facts.is_file():
        env["TRUSTED_FACTS_PATH"] = str(trusted_facts)
    if cal_path.is_file():
        env["CALIBRATION_PATH"] = str(cal_path)

    procs: list[subprocess.Popen[bytes]] = []
    try:
        print(f"Starting FastAPI backend on http://127.0.0.1:{args.api_port} (db={args.mongo_db})...")
        backend_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.api_port),
            ],
            cwd=str(BACKEND_DIR),
            env=env,
        )
        procs.append(backend_proc)

        if not args.no_serve and (FRONTEND_DIR / "package.json").is_file():
            print(f"Starting Vite dashboard on http://localhost:{args.ui_port}...")
            ui_proc = subprocess.Popen(
                ["npm", "run", "dev", "--", "--port", str(args.ui_port)],
                cwd=str(FRONTEND_DIR),
                env=env,
            )
            procs.append(ui_proc)

        time.sleep(1.5)

        print(f"Streaming simulated feed from {manifest_path}...")
        sim_cmd = [
            sys.executable,
            "-m",
            "simulator.run",
            "--manifest",
            str(manifest_path),
            "--interval",
            str(args.interval),
            "--burst",
            str(args.burst),
        ]
        subprocess.run(sim_cmd, cwd=str(BACKEND_DIR), env=env, check=True)

        print("Waiting for watcher + orchestrator to complete all posts...")
        total = asyncio.run(
            _wait_for_pipeline_completion(args.mongo_uri, args.mongo_db, timeout_s=90.0)
        )
        print(f"All {total} posts processed.")

        settings = Settings(
            _env_file=None,
            mongo_uri=args.mongo_uri,
            mongo_db=args.mongo_db,
            data_dir=target_data,
            calibration_path=cal_path,
            trusted_facts_path=trusted_facts if trusted_facts.is_file() else REPO_ROOT / "data" / "trusted_facts.json",
            tool_weights_version=args.weights_version,
            llm_provider=env["LLM_PROVIDER"],  # type: ignore[arg-type]
            classifier_provider=env["CLASSIFIER_PROVIDER"],  # type: ignore[arg-type]
        )
        report = asyncio.run(
            run_evaluation(
                settings=settings,
                weights_version=args.weights_version,
                held_out_generator=args.held_out_generator,
            )
        )
        md = format_report_markdown(report)
        report_path = target_data / "eval_report.md"
        report_path.write_text(md, encoding="utf-8")
        print("\n" + md)
        print(f"Saved evaluation report to {report_path}")

        if args.no_serve:
            return 0

        print(
            f"\nDemo is live at http://localhost:{args.ui_port} (API: http://127.0.0.1:{args.api_port}). "
            "Press Ctrl+C to stop."
        )
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping demo...")
        return 0
    finally:
        _terminate_procs(procs)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    raise SystemExit(main())

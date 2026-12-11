# Xpose

Autonomous agent for the CyberPeace Foundation ISR challenge (PS-01, Agentic AI Tools).
It watches a **simulated** multi-platform feed, detects deepfakes and AI-generated
disinformation, and returns an evidence-backed verdict: **detect → verify → explain**.

> Sandbox only: no real platforms, no real personal data. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) and [AGENTS.md](AGENTS.md).

## Status

- **Phase 0:** FastAPI app (`/health`), MongoDB connection + indexes, pydantic models for every collection, LLM wrapper with mock mode.
- **Phase 1:** Manifest validator and multi-platform feed simulator with coordinated campaigns and strict label isolation.
- **Phase 2:** Automatic background watcher loop, configurable single-module triage scoring (virality, source/bot-timing risk, Pillow quick media-risk check with capped auxiliary bonuses and an explicit single-signal safeguard floor), step-0 `agent_logs` breakdown rows, and a dev-split threshold tuner (`eval.tune_triage`).

## Layout

```
backend/
  app/
    main.py          FastAPI app (/health + watcher lifespan task)
    config.py        agent settings from env / .env
    db.py            async MongoDB client, collections, indexes
    models.py        pydantic schemas + ToolResult / Verdict contracts
    llm.py           provider wrapper (mock | openai_compatible)
    watcher.py       async polling loop for NEW posts + step-0 agent_logs
    triage.py        configurable triage scoring module
    orchestrator.py verdict.py tools/   (stubs)
  simulator/         feed simulator ("the outside world"); writes posts + ground_truth
  eval/              evaluation only (schemas.py, tune_triage.py); sole reader of ground_truth
  scripts/           CLI utilities (validate_manifest)
  tests/
frontend/            React dashboard (later phase)
data/                manifest.csv + media you supply; feed/ = simulator copies (git-ignored)
```

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- MongoDB on `localhost:27017` (optional for unit tests; `/health` reports `db: unavailable` without it).
  Quick option: `docker run -d -p 27017:27017 --name xpose-mongo mongo:7`

## Run Backend (Auto-Starts Watcher)

```bash
cp .env.example .env          # defaults to LLM_PROVIDER=mock, WATCHER_ENABLED=true
cd backend
uv sync                       # creates .venv with app + dev deps
uv run uvicorn app.main:app --reload
curl localhost:8000/health    # {"status":"ok","db":"ok","llm_provider":"mock"}
```

While the backend is running, the watcher automatically polls `posts` with `pipeline_status="NEW"`, computes `triage_score`, sets `TRIAGED_SAFE` or `INVESTIGATING`, and writes the full breakdown as a `step_sequence=0` (`tool_name="triage"`) row in `agent_logs`.

## Validate Manifest, Run Simulator & Tune Triage Threshold

Populate `data/manifest.csv` (`file,media_type,platform_type,caption,is_fake,fake_type,campaign_id,generator,split`) and place your media under `data/`. Or generate placeholder fixtures for testing:

```bash
cd backend
# Validate data/manifest.csv (or pass --manifest PATH)
uv run python -m scripts.validate_manifest

# Stream posts into MongoDB (pass --reset to clear posts, ground_truth, and data/feed/)
uv run python -m simulator.run --interval 2

# Sweep triage thresholds on the dev split and report fake recall & pass-through
uv run python -m eval.tune_triage --split dev
```

## Test

```bash
cd backend
uv run pytest -v
```

MongoDB integration tests use throwaway `xpose_test*` databases and are skipped automatically if MongoDB is unreachable.

## Configuration

All config lives in `.env` (see [.env.example](.env.example)), including watcher polling (`WATCHER_ENABLED`, `WATCHER_POLL_INTERVAL_S`, `WATCHER_BATCH_SIZE`) and triage weights/thresholds (`TRIAGE_THRESHOLD`, `TRIAGE_WEIGHT_*`, `TRIAGE_SAFEGUARD_KNEE`, `TRIAGE_SAFEGUARD_SLOPE`, `TRIAGE_DIMENSION_CAP`, `TRIAGE_CAPTION_URGENCY_CAP`).

## Hard rules enforced in code

- Agent code under `backend/app/` never references `ground_truth`, `manifest.csv`, `eval`, or `simulator`; `tests/test_isolation.py` fails if it does.
- Posted media is copied to `data/feed/<uuid>.<ext>` and `posts` documents contain zero label fields (`tests/test_simulator.py`).
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

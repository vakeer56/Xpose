# Xpose

Autonomous agent for the CyberPeace Foundation ISR challenge (PS-01, Agentic AI Tools).
It watches a **simulated** multi-platform feed, detects deepfakes and AI-generated
disinformation, and returns an evidence-backed verdict: **detect → verify → explain**.

> Sandbox only: no real platforms, no real personal data. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) and [AGENTS.md](AGENTS.md).

## Status

- **Phase 0:** FastAPI app (`/health`), MongoDB connection + indexes, pydantic models for every collection, LLM wrapper with mock mode.
- **Phase 1:** Manifest validator and multi-platform feed simulator with coordinated campaigns and strict label isolation.

## Layout

```
backend/
  app/
    main.py          FastAPI app (/health)
    config.py        agent settings from env / .env
    db.py            async MongoDB client, collections, indexes
    models.py        pydantic schemas + ToolResult / Verdict contracts
    llm.py           provider wrapper (mock | openai_compatible)
    watcher.py triage.py orchestrator.py verdict.py tools/   (stubs)
  simulator/         feed simulator ("the outside world"); writes posts + ground_truth
  eval/              evaluation only; the sole reader of ground_truth
  scripts/           CLI utilities (validate_manifest)
  tests/
frontend/            React dashboard (later phase)
data/                manifest.csv + media you supply; feed/ = simulator copies (git-ignored)
```

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- MongoDB on `localhost:27017` (optional for unit tests; `/health` reports `db: unavailable` without it).
  Quick option: `docker run -d -p 27017:27017 --name xpose-mongo mongo:7`

## Run Backend

```bash
cp .env.example .env          # defaults to LLM_PROVIDER=mock, no keys needed
cd backend
uv sync                       # creates .venv with app + dev deps
uv run uvicorn app.main:app --reload
curl localhost:8000/health    # {"status":"ok","db":"ok","llm_provider":"mock"}
```

## Validate Manifest & Run Feed Simulator

Populate `data/manifest.csv` (`file,media_type,platform_type,caption,is_fake,fake_type,campaign_id,generator,split`) and place your media under `data/`. Or generate placeholder fixtures for testing:

```bash
cd backend
# Validate data/manifest.csv (or pass --manifest PATH)
uv run python -m scripts.validate_manifest

# Stream posts into MongoDB (pass --reset to clear posts, ground_truth, and data/feed/)
uv run python -m simulator.run --interval 2

# Optional: build a placeholder demo fixture (no real people) and run against it
uv run python -m tests.fixtures.placeholders tests/fixtures/demo
uv run python -m scripts.validate_manifest --manifest tests/fixtures/demo/manifest.csv
uv run python -m simulator.run --manifest tests/fixtures/demo/manifest.csv --interval 0.2
```

## Test

```bash
cd backend
uv run pytest -v
```

MongoDB integration tests use throwaway `xpose_test*` databases and are skipped automatically if MongoDB is unreachable.

## Configuration

All config lives in `.env` (see [.env.example](.env.example)). To use a real LLM, set
`LLM_PROVIDER=openai_compatible` plus `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.

## Hard rules enforced in code

- Agent code under `backend/app/` never references `ground_truth`, `manifest.csv`, `eval`, or `simulator`; `tests/test_isolation.py` fails if it does.
- Posted media is copied to `data/feed/<uuid>.<ext>` and `posts` documents contain zero label fields (`tests/test_simulator.py`).
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

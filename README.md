# Xpose

Autonomous agent for the CyberPeace Foundation ISR challenge (PS-01, Agentic AI Tools).
It watches a **simulated** multi-platform feed, detects deepfakes and AI-generated
disinformation, and returns an evidence-backed verdict: **detect → verify → explain**.

> Sandbox only: no real platforms, no real personal data. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md).

## Status

**Phase 0: scaffold & schemas.** FastAPI app with `/health`, MongoDB connection + indexes,
pydantic models for every collection, LLM wrapper with mock mode. Detection logic is not implemented yet.

## Layout

```
backend/
  app/
    main.py          FastAPI app (/health)
    config.py        settings from env / .env
    db.py            async MongoDB client, collections, indexes
    models.py        pydantic schemas + ToolResult / Verdict contracts
    llm.py           provider wrapper (mock | openai_compatible)
    simulator/ watcher.py triage.py orchestrator.py verdict.py tools/   (stubs)
  eval/              evaluation only; the sole owner of ground-truth labels
  tests/
frontend/            React dashboard (later phase)
data/                authentic/, fake/<type>/, manifest.csv
```

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- MongoDB on `localhost:27017` (optional for tests; `/health` reports `db: unavailable` without it).
  Quick option: `docker run -d -p 27017:27017 --name xpose-mongo mongo:7`

## Run

```bash
cp .env.example .env          # defaults to LLM_PROVIDER=mock, no keys needed
cd backend
uv sync                       # creates .venv with app + dev deps
uv run uvicorn app.main:app --reload
curl localhost:8000/health    # {"status":"ok","db":"ok","llm_provider":"mock"}
```

## Test

```bash
cd backend
uv run pytest -v
```

The MongoDB integration test uses a throwaway `xpose_test` database and is skipped if MongoDB is unreachable.

## Configuration

All config lives in `.env` (see [.env.example](.env.example)). To use a real LLM, set
`LLM_PROVIDER=openai_compatible` plus `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.

## Hard rules enforced in code

- Agent code under `backend/app/` never references ground truth; `tests/test_isolation.py` fails if it does.
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

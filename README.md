# Xpose

Autonomous agent for the CyberPeace Foundation ISR challenge (PS-01, Agentic AI Tools).
It watches a **simulated** multi-platform feed, detects deepfakes and AI-generated
disinformation, and returns an evidence-backed verdict: **detect → verify → explain**.

> Sandbox only: no real platforms, no real personal data. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) and [AGENTS.md](AGENTS.md).

## Status

- **Phase 0:** FastAPI app (`/health`), MongoDB connection + indexes, pydantic models for every collection, LLM wrapper with mock mode.
- **Phase 1:** Manifest validator and multi-platform feed simulator with coordinated campaigns and strict label isolation.
- **Phase 2:** Automatic background watcher loop, configurable single-module triage scoring, step-0 `agent_logs` breakdown rows, and a dev-split threshold tuner (`eval.tune_triage`).
- **Phase 3:** Forensic tools behind `run(post) -> ToolResult{score, finding, reliability, details}`:
  - `metadata.py`: EXIF / IPTC `DigitalSourceType` XMP / PNG text / container inspection (`trainedAlgorithmicMedia` vs `compositeWithTrainedAlgorithmicMedia` / Apple Photos Clean Up vs `minorHumanEdits` vs `digitalCapture`/`computationalCapture`, lowered reliability on missing EXIF and `FFmpeg`/`Lavf` transcode tags, and `camera_exif_present` + `marker_type` in `details`).
  - `provenance.py`: 64-bit `imagehash` `dHash` split into **8×8-bit bands** in `media_fingerprints` (guarantees candidate retrieval up to Hamming distance `7` with bounded `.limit(...)` indexed queries and exact Python Hamming verification; treats benign duplicate reshares neutrally unless paired with a conflicting caption or multi-young-account coordination).
  - `classifier.py`: swappable `ClassifierBackend` interface (`mock` default or lazy-loaded `huggingface`) with OpenCV video keyframe sampling.
  - `claim_check.py`: routes claim extraction through `app.llm` (with an offline deterministic mock fallback) and checks claims strictly against local [data/trusted_facts.json](data/trusted_facts.json) with zero network access.
- **Phase 4:** LLM Orchestrator (`orchestrator.py`):
  - Atomically claims `INVESTIGATING` posts using a unique `(post_id, step_sequence)` index on `agent_logs` (`step_sequence=1` lock before executing tools, leaving `pipeline_status="INVESTIGATING"` until Phase 5 writes a verdict).
  - Treats `post.caption` as untrusted data inside escaped `<untrusted_caption>` delimiters, validates LLM planner output strictly against remaining eligible tools, and forbids LLM label emission.
  - Logs both executed tools and skipped tools (with skip reasons) to `agent_logs` (`step_sequence = 1..K`) and returns `InvestigationResult` (`tool_results`, `skipped_tools`, `interim_confidence`, `stop_reason` in `{"confidence", "cap", "exhausted"}`).

> **Disclaimer on `CLASSIFIER_PROVIDER=mock`:** The default mock visual classifier (`MockClassifierBackend`) is a lightweight pixel-statistics stub that **only keeps the pipeline runnable offline without API keys or model weight downloads—it is not a real deepfake or AI-image detector.** Set `CLASSIFIER_PROVIDER=huggingface` (with a real pretrained vision detector model) or inject a real `ClassifierBackend` for actual visual detection.

## Layout

```
backend/
  app/
    main.py          FastAPI app (/health + watcher & orchestrator lifespan tasks)
    config.py        agent settings from env / .env
    db.py            async MongoDB client, collections, unique indexes
    models.py        pydantic schemas + ToolResult / Verdict contracts
    llm.py           provider wrapper (mock | openai_compatible)
    watcher.py       async polling loop for NEW posts + step-0 agent_logs
    triage.py        configurable triage scoring module
    orchestrator.py  LLM tool planner, atomic claiming, interim confidence & step-1..K logs
    tools/           metadata.py, provenance.py, classifier.py, claim_check.py
    verdict.py       (Phase 5 stub)
  simulator/         feed simulator ("the outside world"); writes posts + ground_truth
  eval/              evaluation only (schemas.py, tune_triage.py); sole reader of ground_truth
  scripts/           CLI utilities (validate_manifest)
  tests/
frontend/            React dashboard (later phase)
data/                manifest.csv, trusted_facts.json, media you supply; feed/ = simulator copies
```

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- MongoDB on `localhost:27017` (optional for unit tests; `/health` reports `db: unavailable` without it).
  Quick option: `docker run -d -p 27017:27017 --name xpose-mongo mongo:7`

## Run Backend (Auto-Starts Watcher & Orchestrator)

```bash
cp .env.example .env          # defaults to LLM_PROVIDER=mock, CLASSIFIER_PROVIDER=mock
cd backend
uv sync                       # creates .venv with app + dev deps
uv run uvicorn app.main:app --reload
curl localhost:8000/health    # {"status":"ok","db":"ok","llm_provider":"mock"}
```

## Validate Manifest, Run Simulator & Tune Triage Threshold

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

All config lives in `.env` (see [.env.example](.env.example)), including LLM settings, watcher/triage parameters, `CLASSIFIER_PROVIDER`, `PROVENANCE_*` lookup bounds, `TRUSTED_FACTS_PATH`, and orchestrator controls (`ORCHESTRATOR_ENABLED`, `ORCHESTRATOR_MAX_STEPS=3`, `ORCHESTRATOR_CONFIDENCE_THRESHOLD=0.82`).

## Hard rules enforced in code

- Agent code under `backend/app/` never references `ground_truth`, `manifest.csv`, `eval`, or `simulator`; `tests/test_isolation.py` fails if it does.
- Posted media is copied to `data/feed/<uuid>.<ext>` and `posts` documents contain zero label fields (`tests/test_simulator.py`).
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

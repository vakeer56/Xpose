# Xpose

Autonomous agent for the CyberPeace Foundation ISR challenge (PS-01, Agentic AI Tools).
It watches a **simulated** multi-platform feed, detects deepfakes and AI-generated
disinformation, and returns an evidence-backed verdict: **detect → verify → explain**.

> Sandbox only: no real platforms, no real personal data. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) and [AGENTS.md](AGENTS.md).

## Status

- **Phase 0:** FastAPI app (`/health`), MongoDB connection + indexes, pydantic models for every collection, LLM wrapper with mock mode.
- **Phase 1:** Manifest validator and multi-platform feed simulator with coordinated campaigns and strict label isolation.
- **Phase 2:** Automatic background watcher loop, configurable single-module triage scoring, step-0 `agent_logs` breakdown rows, and a dev-split threshold tuner (`eval.tune_triage`).
- **Phase 3:** Forensic tools behind `run(post) -> ToolResult{score, finding, reliability, details}` (`metadata.py`, `provenance.py`, `classifier.py`, `claim_check.py`).
- **Phase 4:** LLM Orchestrator (`orchestrator.py`) with atomic lease-based claiming on unique `agent_logs (post_id, step_sequence)`, automatic stale-claim recovery after timeout, prompt-injection caption sandboxing, skipped-tool & `cap_dropped_tools` logging, and fault isolation.
- **Phase 5 (Part A & Part B):** Verdict Engine, Perturbation Self-Check & Campaign Detection (`verdict.py`, `campaign.py`, `eval/fit_calibration.py`):
  - Reliability-weighted `tool_weights` fusion (with idempotent v1 startup seeding and version audit logging), offline dev-split Platt calibration (`data/calibration.json`), label disambiguation, abstain band (`UNCERTAIN`), deterministic `summary`/`counterfactual`, and crash-safe `INVESTIGATING → COMPLETED` transitions.
  - **Adversarial self-check:** In-memory media perturbation test (JPEG recompression, resize, center crop across images and sampled video keyframes) setting `fragile=True` and applying `SELF_CHECK_FRAGILE_PENALTY` while preserving `label` whenever a variant flips (without ever writing files to `data/` or polluting `media_fingerprints`, `provenance_edges`, or `campaigns`), plus structural skeptic checks (spoofable-EXIF-only `AUTHENTIC` abstains with zero bonus tool calls so `ORCHESTRATOR_MAX_STEPS` remains a hard cap).
  - **Coordinated campaign detection (`Collections.CAMPAIGNS`):** One `CampaignAlert` per cluster anchored to the earliest `anchor_post_id` (unique index), retroactive `PENDING`-only updates, `AUTHENTIC`-preservation guarantee (all-`AUTHENTIC` clusters stay `AUTHENTIC` with `severity="low"`), and `priority_score` combining `confidence`, config-driven deterministic `harm_potential` keyword rules (civic, emergency, financial, health), and `virality`.
- **Phase 6 (Read-only API, SSE Live Stream & React Dashboard):**
  - Sanitized REST API (`backend/app/api.py`: `/api/stats`, `/api/posts`, `/api/posts/{post_id}`, `/api/media/{post_id}`, `/api/logs`, `/api/queue`, `/api/verdicts/{post_id}`, `/api/campaigns`, `/api/provenance`) with strict CORS (`CORS_ORIGINS`, rejecting `"*"`), zero filesystem path leaks, `__claim__` suppression, and `data/feed/` path-traversal protection.
  - Incremental MongoDB-backed SSE stream (`/api/stream`) emitting snapshot-compatible `post`, `agent_log`, `verdict`, `campaign`, `provenance_edge`, and `heartbeat` events.
  - React + Vite + TypeScript dashboard (`frontend/`) with live Incoming Feed, Live Agent Log, Ranked Reviewer Queue, Proof Card drawer (summary, evidence, confidence %, counterfactual, fragile flag & self-check table), Campaign Alerts, SVG Provenance Graph colored strictly by agent verdicts, empty states, and automatic offline reconnect with exponential backoff.
- **Phase 7 (Reviewer in the Loop & Versioned Tool Weights):**
  - Crash-safe, idempotent confirm/override workflow (`backend/app/reviews.py`, `POST /api/verdicts/{verdict_id}/review`, `GET /api/tool-weights`) storing `Review` rows (with `original_label` & `original_confidence`), updating `human_review_state` (`CONFIRMED` / `OVERRIDDEN`), recomputing `priority_score` (so overridden-to-`AUTHENTIC` drops down the queue), and guarding reviewed verdicts from automated reprocessing or campaign updates.
  - Directional overrides append a synchronized new `version` across all four tools in `tool_weights` (never editing old rows, skipping `UNCERTAIN` overrides), used automatically by later verdicts (with `TOOL_WEIGHTS_VERSION` pinning ready for evaluation) and displayed with before/after diffs in the Proof Card and `Weights` dashboard tab.

> **Disclaimer on `CLASSIFIER_PROVIDER=mock`:** The default mock visual classifier (`MockClassifierBackend`) is a lightweight pixel-statistics stub that **only keeps the pipeline runnable offline without API keys or model weight downloads—it is not a real deepfake or AI-image detector.** Set `CLASSIFIER_PROVIDER=huggingface` (with a real pretrained vision detector model) or inject a real `ClassifierBackend` for actual visual detection.

> **Simulation-tuned timing note (`CAMPAIGN_BURST_MAX_MEDIAN_GAP_S`):** The default `1.5s` synchronized-burst median inter-arrival threshold is **simulation-tuned** to sit between the sandbox simulator's `1.0s` campaign burst cadence (`SIM_CAMPAIGN_BURST_S`) and its `3.0s` normal feed interval (`SIM_INTERVAL_S`), preventing false campaign alerts on organic reshares at the simulator's normal pace. Real production deployments would tune this parameter to observed platform traffic baselines.

## Confidence & Calibration Semantics

Let $P(\text{non-authentic}) = \sigma(a \cdot z + b) \in [0, 1]$ be the Platt-calibrated posterior probability that a post is non-authentic, computed from reliability-weighted (`tool_weight * reliability`) log-odds $z$ over executed tools (skipped tools are treated as **not run**, zero-reliability results carry weight `0`, and `cap_dropped_tools` shrink $|z|$ toward uncertainty):

- **Non-authentic labels (`MANIPULATED`, `AI_GENERATED`, `MISLEADING_CONTEXT`):** `confidence` is explicitly calibrated **$P(\text{non-authentic})$** (minus `SELF_CHECK_FRAGILE_PENALTY` when `fragile=true`), while the specific sub-label is chosen by forensic provenance/context rules.
- **`AUTHENTIC`:** `confidence` is calibrated **$1 - P(\text{non-authentic}) = P(\text{authentic})$** (minus `SELF_CHECK_FRAGILE_PENALTY` when `fragile=true`). Pure campaign coordination never turns an `AUTHENTIC` verdict into a non-authentic one.
- **`UNCERTAIN` (`abstained = true`):** Returned when $P(\text{non-authentic})$ falls inside the abstain band `(0.38, 0.58)`, directional evidence weight is below `VERDICT_MIN_EFFECTIVE_WEIGHT`, high-reliability visual signals directly conflict, `claim_check` was dropped by the step cap on an authentic-leaning post with a substantive caption, or `AUTHENTIC` rested solely on spoofable EXIF without a visual classifier run.

## Layout

```
backend/
  app/
    main.py          FastAPI app (/health + API router + CORS + watcher/orchestrator lifespan)
    api.py           sanitized REST API, review & tool-weights endpoints, incremental SSE /api/stream
    reviews.py       crash-safe confirm/override state machine & synchronized tool_weights versioning
    config.py        agent settings, CORS origins, SSE cadence & harm-potential keyword lists
    db.py            async MongoDB client, collections, unique indexes, tool_weights seeder
    models.py        pydantic schemas + ToolResult / VerdictContract (incl. fragile & self_check)
    llm.py           provider wrapper (mock | openai_compatible)
    watcher.py       async polling loop for NEW posts + step-0 agent_logs
    triage.py        configurable triage scoring module
    orchestrator.py  LLM tool planner, recoverable lease claiming, step-1..K logs
    verdict.py       fusion, calibration, perturbation self-check, priority & COMPLETED
    campaign.py      anchored campaign alerts & PENDING-only retroactive promotion
    tools/           metadata.py, provenance.py, classifier.py, claim_check.py
  simulator/         feed simulator ("the outside world"); writes posts + ground_truth
  eval/              evaluation & offline calibration only (schemas.py, tune_triage.py, fit_calibration.py)
  scripts/           CLI utilities (validate_manifest)
  tests/
frontend/            React + Vite + TypeScript live dashboard (feed, queue, proof card, campaigns, provenance)
data/                manifest.csv, trusted_facts.json, calibration.json (optional), feed/
```

## Run End-to-End (3 Terminals)

```bash
cp .env.example .env          # defaults to LLM_PROVIDER=mock, CLASSIFIER_PROVIDER=mock

# Terminal 1: FastAPI backend + watcher + orchestrator + SSE
cd backend
uv sync
uv run uvicorn app.main:app --reload

# Terminal 2: React + Vite dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev

# Terminal 3: Simulated multi-platform feed
cd backend
uv run python -m scripts.validate_manifest
uv run python -m simulator.run --interval 2

# Optional offline evaluation utilities
uv run python -m eval.tune_triage --split dev
uv run python -m eval.fit_calibration
```

## Test

```bash
cd backend && uv run pytest -v
cd frontend && npm test && npm run build
```

## Hard rules enforced in code

- Agent code under `backend/app/` (including `verdict.py` and `campaign.py`) never references `ground_truth`, `manifest.csv`, `campaign_id`, `eval`, or `simulator`; `tests/test_isolation.py` verifies both token absence and AST imports.
- Posted media is copied to `data/feed/<uuid>.<ext>` and `posts` documents contain zero label fields (`tests/test_simulator.py`).
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

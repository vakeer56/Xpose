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
- **Phase 8 (Evaluation, One-Command Demo & Documentation):**
  - Pinned-version offline evaluator (`backend/eval/evaluate.py`) reading `ground_truth` only inside `eval/`, re-scoring deterministically from logged forensic `tool_results` with a pinned `TOOL_WEIGHTS_VERSION` and calibration file, outputting Markdown and JSON with abstention-excluded and abstention-as-miss metrics, `UNCERTAIN` column, `(n=...)` sample counts, small-sample warnings, 5-bin calibration table (ECE + Brier), per-`fake_type` and `dev`/`test` splits, fragile verdict count, eval-only campaign recall, `--held-out-generator`, and mock-classifier warnings.
  - One-command demo runner (`demo.sh` / `backend/scripts/demo.py`) that copies user-supplied `manifest.csv`, `trusted_facts.json`, `calibration.json`, and media into a fresh data folder (refusing an empty manifest unless `--smoke-test` is passed), resets a separate demo database, launches the backend, Vite dashboard, and simulator, waits for completion, runs evaluation, and cleans up child processes on exit.

> **Disclaimer on `CLASSIFIER_PROVIDER=mock`:** The default mock visual classifier (`MockClassifierBackend`) is a lightweight pixel-statistics stub that **only keeps the pipeline runnable offline without API keys or model weight downloads—it is not a real deepfake or AI-image detector.** To use a real pretrained vision detector (`dima806/ai_vs_real_image_detection`), install the optional `ml` extra (`cd backend && uv sync --extra ml`, which adds pinned `transformers` and CPU-only `torch`) and set `CLASSIFIER_PROVIDER=huggingface` and `CLASSIFIER_MODEL=dima806/ai_vs_real_image_detection` in `.env` (then re-fit calibration on `split=dev`).

> **Simulation-tuned timing note (`CAMPAIGN_BURST_MAX_MEDIAN_GAP_S`):** The default `1.5s` synchronized-burst median inter-arrival threshold is **simulation-tuned** to sit between the sandbox simulator's `1.0s` campaign burst cadence (`SIM_CAMPAIGN_BURST_S`) and its `3.0s` normal feed interval (`SIM_INTERVAL_S`), preventing false campaign alerts on organic reshares at the simulator's normal pace. Real production deployments would tune this parameter to observed platform traffic baselines.

## Confidence & Calibration Semantics

Let $P(\text{non-authentic}) = \sigma(a \cdot z + b) \in [0, 1]$ be the Platt-calibrated posterior probability that a post is non-authentic, computed from reliability-weighted (`tool_weight * reliability`) log-odds $z$ over executed tools (skipped tools are treated as **not run**, zero-reliability results carry weight `0`, and `cap_dropped_tools` shrink $|z|$ toward uncertainty):

- **Non-authentic labels (`MANIPULATED`, `AI_GENERATED`, `MISLEADING_CONTEXT`):** `confidence` is explicitly calibrated **$P(\text{non-authentic})$** (minus `SELF_CHECK_FRAGILE_PENALTY` when `fragile=true`), while the specific sub-label is chosen by forensic provenance/context rules.
- **`AUTHENTIC`:** `confidence` is calibrated **$1 - P(\text{non-authentic}) = P(\text{authentic})$** (minus `SELF_CHECK_FRAGILE_PENALTY` when `fragile=true`). Pure campaign coordination never turns an `AUTHENTIC` verdict into a non-authentic one.
- **`UNCERTAIN` (`abstained = true`):** Returned when $P(\text{non-authentic})$ falls inside the abstain band `(0.38, 0.58)`, directional evidence weight is below `VERDICT_MIN_EFFECTIVE_WEIGHT`, high-reliability visual signals directly conflict, `claim_check` was dropped by the step cap on an authentic-leaning post with a substantive caption, or `AUTHENTIC` rested solely on spoofable EXIF without a visual classifier run.

## Architecture

```mermaid
flowchart LR
  Sim["Feed Simulator\n(simulator/)"] -->|posts + media| DB[("MongoDB\nposts, agent_logs,\nverdicts, campaigns,\ntool_weights")]
  Sim -.->|eval-only labels| GT[("ground_truth\n(eval-only)")]
  DB --> Watcher["Watcher + Triage\n(watcher.py, triage.py)"]
  Watcher --> Orch["LLM Orchestrator\n(orchestrator.py)"]
  Orch --> Tools["Forensic Tools\nMetadata, Provenance,\nClassifier, Claim Check"]
  Tools --> Verdict["Verdict Engine + Self-Check\n+ Campaign Detection"]
  Verdict --> DB
  DB -->|REST + SSE| UI["React Dashboard\n(frontend/)"]
  UI -->|Confirm / Override| Review["Review State Machine\n(reviews.py)"]
  Review -->|New versioned weights| DB
  DB --> Eval["Evaluator\n(eval/evaluate.py)"]
  GT -.-> Eval
```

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
  eval/              evaluation & offline calibration only (schemas.py, tune_triage.py, fit_calibration.py, evaluate.py)
  scripts/           CLI utilities (validate_manifest.py, demo.py)
  tests/
demo.sh              one-command end-to-end demo launcher
frontend/            React + Vite + TypeScript live dashboard (feed, queue, proof card, campaigns, provenance)
data/                manifest.csv, trusted_facts.json, calibration.json (optional), feed/
```

## One-Command Demo

With MongoDB running locally and your media + `data/manifest.csv` in place:

```bash
./demo.sh
```

Or run a quick pipeline smoke test with synthetic placeholder fixtures (its evaluation metrics are meaningless and flagged as such):

```bash
./demo.sh --smoke-test --no-serve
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

# Optional offline evaluation & tuning utilities
uv run python -m eval.tune_triage --split dev
uv run python -m eval.fit_calibration
uv run python -m eval.evaluate --weights-version 1 --output /tmp/eval_report.md --json-output /tmp/eval_report.json
```

## Test

```bash
cd backend && uv run pytest -v
cd frontend && npm test && npm run build
```

## Hard rules enforced in code

- Agent code under `backend/app/` (including `verdict.py` and `campaign.py`) and `backend/scripts/` (including `demo.py`) never references `ground_truth`, `manifest.csv`, `campaign_id`, or `eval.schemas`; `tests/test_isolation.py` verifies both token absence and AST imports.
- Posted media is copied to `data/feed/<uuid>.<ext>` and `posts` documents contain zero label fields (`tests/test_simulator.py`).
- Every forensic tool returns `ToolResult{score, finding, reliability, details}`.

## Responsible AI & Limitations

- **Scope (Detection & Verification Only):** Xpose is designed strictly for media forensics, provenance tracing, claim verification, and coordinated-campaign flagging—not automated takedowns, censorship, or user profiling.
- **Human-in-the-Loop Review:** Flagged posts are ranked in a reviewer queue with plain-language summaries, per-tool evidence, confidence scores, fragility indicators, and counterfactuals so a human reviewer can confirm or override every verdict.
- **Sandbox-Only Data:** All posts, accounts, and engagement counts come from a local simulated feed (`data/manifest.csv` and `simulator/`). No real platforms are scraped and no real personal data is processed.
- **Small-Sample & Mock-Mode Caveats:** Small-sample sandbox evaluation results do not represent real-world accuracy. When `CLASSIFIER_PROVIDER=mock` is used, visual detection is a deterministic offline pixel-statistics stub rather than a real deepfake/AI-image model, and `eval.evaluate` prints a prominent warning so stub metrics are never mistaken for real detection performance.

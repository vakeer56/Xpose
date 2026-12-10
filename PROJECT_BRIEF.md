What we're building
An autonomous agent for the CyberPeace Foundation ISR challenge, Problem Statement 01 (Agentic AI Tools). It monitors a simulated multi-platform feed (social, messaging, video) without anyone submitting content, finds deepfakes and AI-generated disinformation, and returns a verdict with evidence: detect, verify, explain. Scope is detection and verification only.
Hard rules
• Sandbox only. No scraping of real platforms and no real personal data. Every post comes from a local simulated feed.
• The agent must never read ground-truth labels. Only the evaluation script may.
• Original work. Don't copy code from other repositories; use libraries only through their normal install.
• Every verdict carries evidence, a calibrated confidence, and a plain-language summary a non-expert can follow. The agent may abstain with UNCERTAIN.
• Keep false alarms low: authentic content should rarely be flagged.
Architecture
Feed simulator -> MongoDB posts -> Watcher loop -> Triage agent -> LLM orchestrator -> forensic tools (Metadata, Provenance, Classifier, Claim check) -> Verdict engine -> MongoDB and React dashboard. A human reviewer confirms or overrides verdicts in the dashboard, and overrides update tool weights.
Stack
• Agent core: Python 3.11+, FastAPI, pymongo or Motor, asyncio background tasks
• Database: MongoDB
• Dashboard: React (Vite), live updates over SSE or WebSocket
• LLM: a provider-agnostic wrapper configured by environment variables, with a mock mode so everything runs without an API key
• Forensics: Pillow or exifread (metadata), imagehash (perceptual hash), one pretrained AI-image classifier behind an interface, OpenCV for video frames
Repo layout
backend/
  app/
    main.py            # FastAPI app
    config.py
    db.py
    models.py          # pydantic schemas
    simulator/         # feed simulator
    watcher.py         # polling loop
    triage.py
    orchestrator.py
    verdict.py         # fusion, calibration, abstain
    tools/             # metadata.py, provenance.py, classifier.py, claim_check.py
    llm.py             # provider wrapper with mock mode
  eval/                # evaluation scripts
  tests/
frontend/              # React dashboard
data/                  # authentic/, fake/<type>/, manifest.csv
.env.example
README.md
Data model (MongoDB collections)
• posts: post_id, platform_type (social, messaging, video), author_handle, author_followers, account_age_days, caption, media_path, media_type, engagement_count, ingested_at, pipeline_status (NEW, TRIAGED_SAFE, INVESTIGATING, COMPLETED), triage_score.
• agent_logs: log_id, post_id, step_sequence, tool_name, tool_input, tool_output, agent_reasoning, executed_at.
• verdicts: verdict_id, post_id (unique), label, confidence, priority_score, summary, evidence[], abstained, human_review_state (PENDING, CONFIRMED, OVERRIDDEN), decided_at.
• reviews: review_id, verdict_id, action (confirm or override), new_label, note, timestamp.
• provenance_edges: source_post, target_post, hash_distance, relation (duplicate, edited_copy), first_seen.
• tool_weights: tool, weight, version, created_at, reason.
• ground_truth: post_id, label, fake_type. Evaluation only. The agent code must never import or query this.
Verdict contract
{
  "post_id": "...",
  "label": "AUTHENTIC | MANIPULATED | AI_GENERATED | MISLEADING_CONTEXT | UNCERTAIN",
  "confidence": 0.0,
  "priority": 0.0,
  "summary": "plain-language explanation",
  "evidence": [{"tool": "...", "finding": "...", "weight": 0.0, "note": "..."}],
  "abstained": false,
  "counterfactual": "what would change this verdict"
}
Working rules for the coding agent
• Work on one phase at a time. Don't build ahead.
• Before coding a phase, post a short plan, then implement.
• Write tests, run them, and report the results.
• Every forensic tool implements the same interface: run(post) -> ToolResult{score, finding, reliability, details}.
• Keep config in .env and commit a .env.example.
• Everything must run end to end in mock mode with no API keys.
• When done, summarize what was built, what is mocked, and what comes next.

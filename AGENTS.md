# AI Development Rules

## 1. Development Philosophy
- Act as an implementation assistant, not an autonomous architect.
- Never make major architectural decisions without approval.
- Prioritize readable, maintainable and modular code.
- Avoid unnecessary abstractions and overengineering.

## 2. Before Implementing
- Understand the existing project structure.
- Inspect relevant files before modifying them.
- Explain the proposed implementation.
- Identify files that need modification.
- Ask for approval before making significant changes.

## 3. Coding Rules
- Follow the existing architecture and coding conventions.
- Don't introduce new dependencies without approval.
- Don't rewrite working code unnecessarily.
- Don't modify unrelated files.
- Never silently change API contracts or database schemas.
- Keep implementations small and focused.

## 4. Testing
- Write tests for new functionality.
- Run relevant existing tests after changes.
- Never claim something works without verifying it.
- Explain any failing tests.

## 5. Communication
- Explain important implementation decisions.
- Mention trade-offs and potential issues.
- Tell me what changed and why.
- Highlight anything I should understand before proceeding.

## 6. Permissions
- Never delete files, reset databases, or execute destructive commands without approval.
- Never expose secrets or modify production infrastructure without approval.
- Never commit or push changes without explicit permission.

## 7. Control
- Work one feature at a time.
- Wait for my approval at architectural decision points.
- Stop and ask when requirements are ambiguous.
- I retain final authority over all technical decisions.

## 8. Repo Layout
Supersedes the layout in PROJECT_BRIEF.md where they differ.

```
backend/
  app/                 # agent code: MUST NOT read labels or import simulator/ or eval/
    main.py            # FastAPI app
    config.py
    db.py
    models.py          # pydantic schemas
    watcher.py         # polling loop
    triage.py
    orchestrator.py
    verdict.py         # fusion, calibration, abstain
    tools/             # metadata.py, provenance.py, classifier.py, claim_check.py
    llm.py             # provider wrapper with mock mode
  simulator/           # feed simulator ("the outside world"); writes posts + ground_truth
  eval/                # evaluation scripts; the only readers of ground_truth
  scripts/             # CLI utilities (e.g. validate_manifest)
  tests/
frontend/              # React dashboard
data/                  # manifest.csv + media you supply; feed/ = simulator copies (git-ignored)
.env.example
README.md
```

- Posted media is copied to `data/feed/<post_id>.<ext>` so paths never reveal labels.
- Labels (`is_fake`, `fake_type`, `campaign_id`, `generator`, `split`) live only in `ground_truth`.
from fastapi.testclient import TestClient

from app import db, main, orchestrator, watcher


def test_health_ok_with_db(monkeypatch):
    async def fake_ping():
        return True

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(db, "ping", fake_ping)
    monkeypatch.setattr(db, "ensure_indexes", noop)
    monkeypatch.setattr(db, "seed_default_tool_weights", noop)
    monkeypatch.setattr(watcher, "run_loop", noop)
    monkeypatch.setattr(orchestrator, "run_loop", noop)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "db": "ok", "llm_provider": "mock"}


def test_health_reports_db_unavailable(monkeypatch):
    async def fake_ping():
        return False

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(db, "ping", fake_ping)
    monkeypatch.setattr(watcher, "run_loop", noop)
    monkeypatch.setattr(orchestrator, "run_loop", noop)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"] == "unavailable"

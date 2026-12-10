from fastapi.testclient import TestClient

from app import db, main


def test_health_ok_with_db(monkeypatch):
    async def fake_ping():
        return True

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(db, "ping", fake_ping)
    monkeypatch.setattr(db, "ensure_indexes", noop)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "db": "ok", "llm_provider": "mock"}


def test_health_reports_db_unavailable(monkeypatch):
    async def fake_ping():
        return False

    monkeypatch.setattr(db, "ping", fake_ping)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"] == "unavailable"

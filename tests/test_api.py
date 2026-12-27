from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from athleteos.agent.graph import AgentResult


class StubAgent:
    def __init__(self):
        self.calls = 0

    def ask(self, q):
        self.calls += 1
        return AgentResult(q, "Answer [sql]", "sql", [{"id": "sql", "name": "Database query", "kind": "sql"}],
                           True, sql="SELECT 1", latency_s=0.1, tokens=10, cost_usd=0.0001)


@pytest.fixture
def client(monkeypatch):
    from athleteos.api import main

    agent = StubAgent()
    rt = SimpleNamespace(agent=agent, counts={"cricketers": 129}, fingerprint="abc",
                         index=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(main, "get_runtime", lambda: rt)
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 3)
    with TestClient(main.app) as c:
        c.agent = agent
        yield c


def test_ask_and_cache(client):
    r = client.post("/api/ask", json={"question": "How many?"})
    assert r.status_code == 200 and r.json()["route"] == "sql" and r.json()["cached"] is False
    r2 = client.post("/api/ask", json={"question": "  how many  "})
    assert r2.json()["cached"] is True and client.agent.calls == 1
    assert "llm_calls" not in r.json()


def test_rate_limit(client):
    codes = [client.post("/api/ask", json={"question": f"q{i}"}).status_code for i in range(4)]
    assert codes[-1] == 429


def test_validation_and_health(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["data"]["cricketers"] == 129
    assert client.get("/").status_code == 200
    assert client.head("/").status_code == 200  # platform port probes use HEAD
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/examples").json()

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from uniassist import api


@pytest.fixture()
def client(pipeline):
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["mode"] == "lite" and body["chunks"] > 0


def test_ask_returns_sources(client):
    response = client.post("/ask", json={"question": "Combien coûte un repas au restaurant universitaire ?"})
    assert response.status_code == 200
    body = response.json()
    assert not body["refused"] and "3,30" in body["answer"]
    assert body["sources"][0]["url"].endswith("/vie-etudiante/restauration")


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_stats(client):
    body = client.get("/stats").json()
    assert body["chunk_size"] == 500 and body["retrieve_k"] == 50 and body["pages"] == 10

import pytest
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from backend import main
from backend.core import Chunk, REFUSAL

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.retriever, "search", lambda question: [Chunk("Git is a version control system.", "04-version-control-delivery.pdf", 1, 0.8)] if "git" in question.lower() else [])
    monkeypatch.setattr(main.generator, "answer", lambda *_: "Git is a version control system. [1]")
    return TestClient(main.app)

def test_health(client):
    assert client.get("/health").json()["status"] == "ok"

def test_query(client):
    response = client.post("/query", json={"question": "What is Git?"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["source"] == "04-version-control-delivery.pdf"

def test_refusal(client):
    response = client.post("/query", json={"question": "What is the capital of France?"})
    assert response.json()["answer"] == REFUSAL

def test_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_model_switching(client, monkeypatch):
    modes = []
    monkeypatch.setattr(main, 'adapter_available', lambda: True)
    def answer(question, chunks, mode):
        modes.append((mode, question, chunks))
        return {'topic':'Git', 'answer':'Git records history.', 'source_ids':[1]}
    monkeypatch.setattr(main.generator, 'answer', answer)
    for mode in ('finetuned', 'base', 'finetuned'):
        response = client.post('/query', json={'question':'What is Git?', 'model_mode':mode})
        assert response.status_code == 200
        assert response.json()['model_mode'] == mode
        assert response.json()['has_citations']
    assert [row[0] for row in modes] == ['finetuned', 'base', 'finetuned']
    assert modes[0][1:] == modes[1][1:] == modes[2][1:]
    assert client.post('/query', json={'question':'What is Git?', 'model_mode':'unknown'}).status_code == 422


def test_missing_adapter_does_not_silently_fallback(client, monkeypatch):
    monkeypatch.setattr(main, 'adapter_available', lambda: False)
    assert client.post('/query', json={'question':'What is Git?', 'model_mode':'finetuned'}).status_code == 503

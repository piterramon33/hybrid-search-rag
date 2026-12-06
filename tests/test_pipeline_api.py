import pytest
from fastapi.testclient import TestClient

from hybrid_search_rag.api import app, get_pipeline
from hybrid_search_rag.config import get_settings


def test_ingest_is_incremental(pipeline, settings):
    first = pipeline.ingest()
    assert first.documents == 5 and first.chunks == first.upserted > 0
    assert len(pipeline.dense.vectors) == first.chunks

    again = pipeline.ingest()
    assert again.upserted == 0 and again.deleted == 0

    doc = settings.docs_dir / "expense-policy.md"
    doc.write_text(doc.read_text(encoding="utf-8").replace("75 USD", "80 USD"), encoding="utf-8")
    changed = pipeline.ingest()
    assert changed.upserted >= 1 and changed.deleted >= 1
    assert set(pipeline.dense.vectors) == pipeline.store.ids()

    assert pipeline.ingest(force=True).upserted == changed.chunks


def test_hybrid_retrieval_fuses_both_retrievers(pipeline):
    pipeline.ingest()
    trace = pipeline.retrieve("What does ERR-4031 mean?")
    assert trace.sparse[0].chunk.source == "billing-service.md"
    assert trace.reranked[0].chunk.source == "billing-service.md"
    assert len(trace.reranked) <= pipeline.settings.top_k
    assert len(trace.fused) >= len(trace.sparse)


def test_answer_is_verified_end_to_end(pipeline):
    pipeline.ingest()
    out = pipeline.answer("How fast must a P1 page be acknowledged before escalation?")
    assert out.result.verified
    assert out.result.claims and out.result.claims[0].citations[0].valid
    assert "[1]" in out.result.answer


@pytest.fixture
def client(pipeline, settings):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_flow(client):
    assert client.get("/health").json() == {"status": "ok", "chunks_indexed": 0}
    assert client.post("/query", json={"question": "When can I deploy?"}).status_code == 409

    ingest = client.post("/ingest", json={})
    assert ingest.status_code == 200 and ingest.json()["chunks"] > 0

    res = client.post("/query", json={"question": "When are production deploys allowed?", "debug": True})
    body = res.json()
    assert res.status_code == 200
    assert body["verified"] and body["answerable"] and body["unsupported_claims"] == 0
    assert body["sources"][0]["number"] == 1
    assert set(body["trace"]) == {"dense", "sparse", "fused", "reranked", "timings_ms"}

    search = client.post("/search", json={"question": "svc-billing-ledger rate limit"})
    assert search.json()["results"][0]["source"] == "billing-service.md"


def test_api_key_required_when_configured(client, settings):
    settings.rag_api_key = "test-key"
    assert client.post("/search", json={"question": "deploy"}).status_code == 401
    ok = client.post("/search", json={"question": "deploy"}, headers={"X-API-Key": "test-key"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200  # health stays open


def test_validation_errors(client):
    assert client.post("/query", json={"question": "x"}).status_code == 422
    assert client.post("/query", json={"question": "valid question", "top_k": 50}).status_code == 422

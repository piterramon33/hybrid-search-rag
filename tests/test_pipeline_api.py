from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from hybrid_search_rag.api import app, get_pipeline, get_rate_limiter
from hybrid_search_rag.chunking import chunk_id
from hybrid_search_rag.cli import _is_loopback, main
from hybrid_search_rag.config import ConfigError, Settings, get_settings
from hybrid_search_rag.pipeline import IndexOutOfDate
from hybrid_search_rag.ratelimit import RateLimiter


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


def test_load_existing_index_rebuilds_the_store_without_writing(pipeline, settings):
    pipeline.ingest()
    vectors = dict(pipeline.dense.vectors)
    calls = pipeline.dense.upsert_calls
    settings.chunk_store_path.unlink()  # a fresh machine: the index is filled, the local store is not
    pipeline.store.reload()
    assert len(pipeline.store) == 0

    check = pipeline.load_existing_index()
    assert check.documents == 5 and check.chunks == len(vectors) and check.not_in_docs == 0
    assert pipeline.store.ids() == set(vectors)
    assert pipeline.dense.vectors == vectors and pipeline.dense.upsert_calls == calls  # Pinecone untouched
    assert pipeline.retrieve("What does ERR-4031 mean?").sparse  # BM25 rebuilt from the store


def test_load_existing_index_refuses_docs_the_index_lacks(pipeline, settings):
    pipeline.ingest()
    doc = settings.docs_dir / "expense-policy.md"
    doc.write_text(doc.read_text(encoding="utf-8").replace("75 USD", "80 USD"), encoding="utf-8")
    before = pipeline.store.ids()
    with pytest.raises(IndexOutOfDate, match=r"chunks are not in namespace .*expense-policy\.md"):
        pipeline.load_existing_index()
    assert pipeline.store.ids() == before  # the store is left as it was


def test_index_embedded_without_headings_is_replaced(pipeline):
    """Vectors made before titles were embedded: --no-embed refuses them, a plain ingest redoes them all."""
    pipeline.ingest()
    old = [replace(c, id=chunk_id(c.source, c.start_index, c.text)) for c in pipeline.store.all()]
    pipeline.store.replace_all(old)
    pipeline.dense.vectors = {c.id: c for c in old}

    with pytest.raises(IndexOutOfDate):
        pipeline.load_existing_index()
    stats = pipeline.ingest()
    assert stats.upserted == stats.deleted == stats.chunks == len(old)
    assert set(pipeline.dense.vectors) == pipeline.store.ids()
    assert not pipeline.store.ids() & {c.id for c in old}


def test_load_existing_index_counts_vectors_of_no_current_chunk(pipeline):
    pipeline.ingest()
    pipeline.dense.vectors["stale-id"] = next(iter(pipeline.dense.vectors.values()))
    assert pipeline.load_existing_index().not_in_docs == 1


def test_cli_ingest_no_embed(pipeline, settings, monkeypatch, capsys):
    import hybrid_search_rag.config as config
    import hybrid_search_rag.pipeline as pipeline_module

    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline_module, "build_pipeline", lambda s, generate=True: pipeline)
    assert main(["ingest", "--no-embed"]) == 1  # empty namespace: every chunk is missing
    assert "chunks are not in namespace" in capsys.readouterr().err
    pipeline.ingest()
    assert main(["ingest", "--no-embed"]) == 0
    assert '"not_in_docs": 0' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["ingest", "--no-embed", "--force"])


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


def use_limiter(per_minute: int, per_day: int = 0) -> None:
    limiter = RateLimiter([(per_minute, 60.0), (per_day, 86400.0)])
    app.dependency_overrides[get_rate_limiter] = lambda: limiter


@pytest.fixture
def client(pipeline, settings):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_settings] = lambda: settings
    use_limiter(settings.rate_limit_per_minute, settings.rate_limit_per_day)  # fresh count per test
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_paid_routes_are_rate_limited(client):
    use_limiter(per_minute=2)
    # The index is empty, so /query answers 409 without calling any API; it still counts.
    for _ in range(2):
        assert client.post("/query", json={"question": "When can I deploy?"}).status_code == 409
    for route, body in (("/query", {"question": "When can I deploy?"}), ("/search", {"question": "x"})):
        res = client.post(route, json=body)
        assert res.status_code == 429, route
        assert 1 <= int(res.headers["Retry-After"]) <= 60
    assert client.get("/health").status_code == 200  # free routes are not limited


def test_rejected_keys_do_not_use_up_the_limit(client, settings):
    settings.rag_api_key = "right-key"
    use_limiter(per_minute=1)

    def ask(key):
        return client.post("/query", headers={"X-API-Key": key}, json={"question": "Deploys?"}).status_code

    assert [ask("wrong") for _ in range(3)] == [401, 401, 401]
    assert ask("right-key") == 409  # got through the limit; the index is just empty
    assert ask("right-key") == 429


def test_rate_limit_zero_means_no_limit(client):
    use_limiter(per_minute=0)
    for _ in range(50):
        assert client.post("/query", json={"question": "When can I deploy?"}).status_code == 409


def test_rate_limit_settings_default_and_reject_negatives():
    defaults = Settings(_env_file=None)
    assert defaults.rate_limit_per_minute == 30 and defaults.rate_limit_per_day == 0
    with pytest.raises(ValueError):
        Settings(_env_file=None, rate_limit_per_minute=-1)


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


def test_routes_refuse_when_no_key_and_no_opt_out(client, settings):
    settings.allow_unauthenticated = False
    res = client.post("/search", json={"question": "deploy"})
    assert res.status_code == 503 and "RAG_API_KEY" in res.json()["detail"]
    assert client.get("/health").status_code == 200  # health stays open


def test_key_is_checked_before_the_pipeline_is_built(client, settings):
    # Without service keys the pipeline raises ConfigError (503). A caller with no X-API-Key
    # must still get 401 first, so an unconfigured service reveals nothing to them.
    def unconfigured():
        raise ConfigError("COHERE_API_KEY is not set")

    settings.rag_api_key = "test-key"
    app.dependency_overrides[get_pipeline] = unconfigured
    assert client.post("/query", json={"question": "When can I deploy?"}).status_code == 401
    headers = {"X-API-Key": "test-key"}
    assert client.post("/query", json={"question": "When can I deploy?"}, headers=headers).status_code == 503


KEY_NAMES = ["anthropic_api_key", "cohere_api_key", "pinecone_api_key", "rag_api_key"]


@pytest.mark.parametrize("name", KEY_NAMES)
@pytest.mark.parametrize("blank", ["", "  ", "\ufeff", "\ufeff \r\n"])
def test_blank_key_counts_as_unset(name, blank):
    assert getattr(Settings(_env_file=None, **{name: blank}), name) is None


@pytest.mark.parametrize("name", KEY_NAMES)
@pytest.mark.parametrize("saved", ["a-key", "\ufeffa-key", " a-key\r\n", "\ufeff a-key "])
def test_keys_are_cleaned_when_read_from_the_environment(monkeypatch, name, saved):
    monkeypatch.setenv(name.upper(), saved)
    assert getattr(Settings(_env_file=None), name) == "a-key"


@pytest.mark.parametrize(
    "key, allow, starts",
    [("test-key", False, True), (None, True, True), (None, False, False)],
)
def test_startup_needs_a_key_or_an_explicit_opt_out(client, settings, key, allow, starts):
    settings.rag_api_key, settings.allow_unauthenticated = key, allow
    if starts:
        with TestClient(app):  # runs the lifespan
            pass
    else:
        with pytest.raises(RuntimeError, match="RAG_API_KEY is not set"), TestClient(app):
            pass


# ---- `hybrid-rag serve` --------------------------------------------------------
@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    """No .env, no key and no opt-out in the environment; restored afterwards."""
    monkeypatch.chdir(tmp_path)
    for name in ("RAG_API_KEY", "ALLOW_UNAUTHENTICATED"):
        # setenv first so monkeypatch records the original state and restores it, including
        # the ALLOW_UNAUTHENTICATED that `serve` itself sets.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: started.append(kw["host"]))
    get_settings.cache_clear()
    yield started
    get_settings.cache_clear()


def test_serve_refuses_a_public_address_without_a_key(clean_env, capsys):
    assert main(["serve", "--host", "0.0.0.0"]) == 1
    assert clean_env == [] and "RAG_API_KEY is not set" in capsys.readouterr().err


def test_serve_on_loopback_without_a_key_starts_the_app(clean_env):
    assert main(["serve"]) == 0 and clean_env == ["127.0.0.1"]
    with TestClient(app):  # the real app picks up the opt-out that serve set
        pass


def test_serve_on_a_public_address_with_a_key(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "test-key")
    assert main(["serve", "--host", "0.0.0.0"]) == 0 and clean_env == ["0.0.0.0"]


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"])
def test_loopback_hosts(host):
    assert _is_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.com"])
def test_non_loopback_hosts(host):
    assert not _is_loopback(host)


def test_validation_errors(client):
    assert client.post("/query", json={"question": "x"}).status_code == 422
    assert client.post("/query", json={"question": "valid question", "top_k": 50}).status_code == 422

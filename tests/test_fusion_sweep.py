"""Configurable RRF weights and the offline `fusion-sweep`, with the offline fakes."""

import json

import pytest
from pydantic import ValidationError

from hybrid_search_rag.cli import main
from hybrid_search_rag.config import Settings, get_settings
from hybrid_search_rag.evaluation import load_cases, run_eval
from hybrid_search_rag.fusion import reciprocal_rank_fusion
from hybrid_search_rag.fusion_sweep import SweepError, check_report, format_sweep, sweep

from .test_eval import CASES_FILE

QUESTION = "How do I fix a currency mismatch on a ledger entry?"


# ---- Settings and pipeline wiring ---------------------------------------------------
def test_weights_default_to_equal_and_reject_nonsense():
    s = Settings(_env_file=None)
    assert (s.rrf_dense_weight, s.rrf_sparse_weight) == (1.0, 1.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rrf_sparse_weight=-0.5)
    with pytest.raises(ValidationError, match="cannot both be 0"):
        Settings(_env_file=None, rrf_dense_weight=0, rrf_sparse_weight=0)


def test_default_weights_leave_fusion_unchanged(pipeline):
    pipeline.ingest()
    trace = pipeline.retrieve(QUESTION)
    plain = reciprocal_rank_fusion(
        [trace.dense, trace.sparse], k=pipeline.settings.rrf_k, limit=pipeline.settings.rerank_candidates
    )
    assert [f.chunk.id for f in trace.fused] == [f.chunk.id for f in plain]


def test_sparse_weight_zero_fuses_to_the_dense_order(pipeline):
    pipeline.ingest()
    pipeline.settings = pipeline.settings.model_copy(update={"rrf_sparse_weight": 0.0})
    trace = pipeline.retrieve(QUESTION)
    dense_ids = [d.chunk.id for d in trace.dense]
    assert [f.chunk.id for f in trace.fused][: len(dense_ids)] == dense_ids


# ---- Sweep ------------------------------------------------------------------------
def make_report(pipeline, **weights) -> tuple[dict, dict]:
    pipeline.ingest()
    if weights:
        pipeline.settings = pipeline.settings.model_copy(update=weights)
    report = run_eval(pipeline, load_cases(CASES_FILE), generate=False).to_dict()
    report = json.loads(json.dumps(report))  # exactly what `eval --out` writes
    return report, {c.id: c for c in pipeline.store.all()}


def row_for(rows, sparse_weight):
    return next(r for r in rows if r.sparse_weight == sparse_weight)


def test_sweep_reproduces_the_report_and_dense_alone(pipeline):
    report, chunks = make_report(pipeline)
    rows = sweep(report, chunks, sparse_weights=(0.0, 0.5, 1.0))
    fused, dense = report["summary"]["retrieval"]["fused"], report["summary"]["retrieval"]["dense"]

    current = row_for(rows, 1.0)  # the report's own setting
    assert current.mrr == pytest.approx(fused["mrr"], abs=1e-3)
    assert all(current.hits[k] == fused[f"hit@{k}"]["n"] for k in (1, 3, 5))

    alone = row_for(rows, 0.0)  # sparse weight 0 is dense alone
    assert alone.mrr == pytest.approx(dense["mrr"], abs=1e-3)
    assert all(alone.hits[k] == dense[f"hit@{k}"]["n"] for k in (1, 3, 5))

    text = format_sweep(rows, report)
    assert "* 1 " in text and "MRR keyword" in text and "reranker is not re-run" in text


def test_sweep_matches_a_report_made_with_other_weights(pipeline):
    # The pipeline and the sweep fuse the same way: a report made at sparse weight 0.5 passes the
    # reproduction check, and its row in the sweep is the one marked as current.
    report, chunks = make_report(pipeline, rrf_sparse_weight=0.5)
    assert report["config"]["rrf_sparse_weight"] == 0.5
    rows = sweep(report, chunks, sparse_weights=(0.5, 1.0))
    assert row_for(rows, 0.5).mrr == pytest.approx(report["summary"]["retrieval"]["fused"]["mrr"], abs=1e-3)
    assert "* 0.5" in format_sweep(rows, report)


def test_reports_from_before_the_weights_existed_still_load(pipeline):
    report, chunks = make_report(pipeline)
    del report["config"]["rrf_dense_weight"], report["config"]["rrf_sparse_weight"]
    check_report(report, chunks)  # treated as 1.0 / 1.0


def test_stale_reports_are_refused(pipeline):
    report, chunks = make_report(pipeline)
    case = next(c for c in report["cases"] if len(c["ranked_ids"]["fused"]) > 1)

    tampered = json.loads(json.dumps(report))
    t = next(c for c in tampered["cases"] if c["id"] == case["id"])
    t["ranked_ids"]["fused"].reverse()
    with pytest.raises(SweepError, match="does not reproduce"):
        check_report(tampered, chunks)

    some_id = case["ranked_ids"]["dense"][0]
    with pytest.raises(SweepError, match="not in the chunk store"):
        check_report(report, {k: v for k, v in chunks.items() if k != some_id})

    answerable = next(c for c in report["cases"] if c["answerable"])
    hit = answerable["ranked_ids"]["fused"][answerable["evidence_ranks"]["fused"][0] - 1]
    edited = dict(chunks)
    edited[hit] = type(chunks[hit])(**{**chunks[hit].to_dict(), "text": "rewritten"})
    with pytest.raises(SweepError, match="evidence ranks differ"):
        check_report(report, edited)


def test_sweep_rejects_bad_input(pipeline):
    report, chunks = make_report(pipeline)
    with pytest.raises(SweepError):
        sweep(report, chunks, sparse_weights=(-1.0,))
    with pytest.raises(SweepError):
        sweep(report, chunks, rrf_ks=(0,))


# ---- CLI ----------------------------------------------------------------------------
@pytest.fixture
def chunk_store_env(pipeline, monkeypatch):
    monkeypatch.setenv("CHUNK_STORE_PATH", str(pipeline.settings.chunk_store_path))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cli_fusion_sweep(pipeline, chunk_store_env, tmp_path, capsys):
    report, _ = make_report(pipeline)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert main(["fusion-sweep", "--report", str(path), "--sparse-weights", "0,1", "--rrf-k", "20,60"]) == 0
    out = capsys.readouterr().out
    assert "* 1 " in out and "\n  0 " in out and " 20 " in out

    assert main(["fusion-sweep", "--report", str(tmp_path / "missing.json")]) == 1
    assert "fusion-sweep:" in capsys.readouterr().err

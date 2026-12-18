"""Eval harness: metric math, the labelled question set, and plumbing with offline fakes.

The fakes only exercise the wiring; retrieval quality is measured by `hybrid-rag eval` against the
real services, so no quality thresholds are asserted here.
"""

import json
from pathlib import Path

import httpx
import pytest

from hybrid_search_rag.chunking import chunk_corpus
from hybrid_search_rag.cli import main
from hybrid_search_rag.config import Settings
from hybrid_search_rag.evaluation import (
    DEFAULT_CASES,
    EvalCase,
    EvalSetError,
    call_with_retry,
    evidence_ranks,
    first_rank,
    format_report,
    hit_at,
    is_transient,
    load_cases,
    missing_evidence,
    recall_at,
    reciprocal_rank,
    run_eval,
    summarize,
)
from hybrid_search_rag.models import Chunk, ScoredChunk

from .conftest import SAMPLE_DOCS

CASES_FILE = Path(__file__).resolve().parents[1] / DEFAULT_CASES


def ranked(*texts: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(Chunk(f"c{i}", "doc.md", "Doc", "", 0, t), score=1.0 / i, rank=i)
        for i, t in enumerate(texts, start=1)
    ]


# ---- Metric math ------------------------------------------------------------------
def test_evidence_ranks_and_metrics():
    case = EvalCase("x", "multi_doc", "q?", evidence=("Alpha  Beta", "gamma"))
    ranks = evidence_ranks(ranked("nothing here", "the alpha beta part", "GAMMA too", "alpha beta"), case)
    assert ranks == [2, 3]  # case- and whitespace-insensitive, first occurrence wins
    assert first_rank(ranks) == 2
    assert not hit_at(ranks, 1) and hit_at(ranks, 2)
    assert recall_at(ranks, 2) == 0.5 and recall_at(ranks, 3) == 1.0
    assert reciprocal_rank(ranks) == 0.5


def test_missing_evidence_scores_zero():
    case = EvalCase("x", "keyword", "q?", evidence=("absent",))
    ranks = evidence_ranks(ranked("a", "b"), case)
    assert ranks == [None] and not hit_at(ranks, 5) and reciprocal_rank(ranks) == 0.0


class HTTPStatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_retry_on_rate_limit_then_succeed():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise HTTPStatusError(429)
        return "ok"

    assert call_with_retry(flaky, waits=(1, 2), sleep=waits.append) == "ok"
    assert waits == [1, 2]

    def broken():
        raise RuntimeError("not transient")

    with pytest.raises(RuntimeError):
        call_with_retry(broken, waits=(1,), sleep=waits.append)
    assert waits == [1, 2]  # no extra wait for a non-transient error


def test_dropped_connection_is_retried():
    # m-hero-sla lost a whole case to "ConnectError: [SSL: UNEXPECTED_EOF_WHILE_READING]".
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred")
        return "ok"

    assert call_with_retry(flaky, waits=(1, 2), sleep=waits.append) == "ok"
    assert waits == [1]


def test_transient_errors():
    class WrappedConnectionError(Exception):
        """Like anthropic.APIConnectionError, raised from the transport error."""

    try:
        try:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        except httpx.RemoteProtocolError as inner:
            raise WrappedConnectionError("Connection error.") from inner
    except WrappedConnectionError as e:
        wrapped = e

    for exc in (
        HTTPStatusError(429),
        HTTPStatusError(503),
        HTTPStatusError(529),
        httpx.ReadTimeout("timed out"),
        wrapped,
        ConnectionResetError(),
    ):
        assert is_transient(exc), exc
    for exc in (HTTPStatusError(400), HTTPStatusError(401), ValueError("bad input"), RuntimeError()):
        assert not is_transient(exc), exc


def test_retries_give_up_after_the_last_wait():
    waits = []

    def down():
        raise HTTPStatusError(503)

    with pytest.raises(HTTPStatusError):
        call_with_retry(down, waits=(1, 2), sleep=waits.append)
    assert waits == [1, 2]


# ---- The labelled question set ---------------------------------------------------
def test_question_set_matches_the_sample_docs():
    """Fails when a doc edit or a chunking change breaks an evidence phrase."""
    cases = load_cases(CASES_FILE)
    defaults = Settings(_env_file=None)
    chunks = chunk_corpus(SAMPLE_DOCS, defaults.chunk_size, defaults.chunk_overlap)
    assert missing_evidence(cases, chunks) == []
    types = {c.type for c in cases}
    assert types == {"keyword", "paraphrase", "multi_doc", "unanswerable"}


@pytest.mark.parametrize(
    "row, message",
    [
        ({"id": "a", "type": "unanswerable", "question": "q", "evidence": ["x"]}, "unanswerable"),
        ({"id": "a", "type": "keyword", "question": "q"}, "unanswerable"),
        ({"id": "a", "type": "nope", "question": "q", "evidence": ["x"]}, "type must be"),
        ({"id": "a", "type": "keyword", "question": "q", "evidence": [""]}, "non-empty"),
        ({"type": "keyword", "question": "q", "evidence": ["x"]}, "KeyError"),
    ],
)
def test_load_cases_rejects_bad_rows(tmp_path, row, message):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(EvalSetError, match=message):
        load_cases(path)


def test_load_cases_rejects_duplicate_ids(tmp_path):
    row = json.dumps({"id": "a", "type": "keyword", "question": "q", "evidence": ["x"]})
    path = tmp_path / "q.jsonl"
    path.write_text(f"# comment\n{row}\n\n{row}\n", encoding="utf-8")
    with pytest.raises(EvalSetError, match="duplicate"):
        load_cases(path)


# ---- Running against the offline pipeline -----------------------------------------
def test_run_eval_scores_every_stage_and_trims_to_top_k(pipeline):
    pipeline.ingest()
    cases = load_cases(CASES_FILE)
    report = run_eval(pipeline, cases, ks=(1, 3, 5), repeats=2, sleep=lambda s: None)

    assert len(report.cases) == len(cases)
    top_k = pipeline.settings.top_k
    assert top_k == 4
    calls = iter(pipeline.generator.calls)
    for c in report.cases:
        assert set(c.ranked_ids) == {"dense", "sparse", "fused", "reranked"}
        reranked = len(c.ranked_ids["reranked"])
        assert reranked == min(5, len(c.ranked_ids["fused"]))  # reranked max(k) deep ...
        assert len(c.generations) == 2
        for _ in range(2):
            question, sent = next(calls)
            assert question == c.question
            assert len(sent) == min(top_k, reranked)  # ... but Claude only gets top_k
    assert any(len(c.ranked_ids["reranked"]) == 5 for c in report.cases)

    summary = summarize(report)
    assert summary["answerable_scored"] == sum(c.answerable for c in cases)
    for row in summary["retrieval"].values():
        assert 0.0 <= row["mrr"] <= 1.0 and row["hit@1"]["of"] == summary["answerable_scored"]
    gen = summary["generation"]
    assert gen["answered_when_answerable"]["of"] == 2 * summary["answerable_scored"]

    text = format_report(report, summary)
    assert "hit@1" in text and "Generation" in text and "Needs a look" in text
    json.dumps(report.to_dict())  # the --out report must be serialisable


def test_retrieval_only_never_calls_the_generator(pipeline):
    pipeline.ingest()
    report = run_eval(pipeline, load_cases(CASES_FILE)[:3], generate=False)
    assert pipeline.generator.calls == []
    assert summarize(report)["generation"] is None
    assert "Generation" not in format_report(report)


def test_run_eval_refuses_an_empty_store(pipeline):
    with pytest.raises(EvalSetError, match="ingest"):
        run_eval(pipeline, load_cases(CASES_FILE))


def test_run_eval_refuses_evidence_missing_from_the_index(pipeline):
    pipeline.ingest()
    with pytest.raises(EvalSetError, match="not-in-any-doc"):
        run_eval(pipeline, [EvalCase("x", "keyword", "q?", evidence=("not-in-any-doc",))])


def test_retrieval_error_is_recorded_not_raised(pipeline):
    pipeline.ingest()

    def boom(question, k):
        raise RuntimeError("pinecone down")

    pipeline.dense.search = boom
    report = run_eval(pipeline, load_cases(CASES_FILE)[:2], generate=False)
    assert all("pinecone down" in c.error for c in report.cases)
    assert summarize(report)["retrieval_errors"] == 2


def test_cli_eval_reports_a_bad_question_file(tmp_path, capsys):
    bad = tmp_path / "q.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert main(["eval", "--cases", str(bad)]) == 1
    assert "eval:" in capsys.readouterr().err

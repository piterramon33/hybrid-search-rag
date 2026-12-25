"""Retrieval and answer-quality eval over a labelled question set (`hybrid-rag eval`).

Each case lists short evidence phrases copied from the docs. A chunk counts as relevant when it
contains one of them (ignoring case and whitespace), so the labels survive re-chunking. Cases with
no evidence are unanswerable: the right outcome is saying the docs don't cover it.

Retrieval is scored at every stage (dense, sparse, fused, reranked) from a single retrieve() call
that reranks at least max(k) deep. Answers are scored on three separate things: did Claude answer
or abstain correctly, did every claim verify, and does the answer contain the expected facts.
A NOT_FOUND answer has no claims and so counts as "verified", which is why abstention is scored
on its own and verification only over questions that were actually answered.
"""

import json
import math
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx
import urllib3

from .generation import GAP_PREFIX
from .models import Chunk, ScoredChunk
from .pipeline import HybridRAG, RetrievalTrace

STAGES = ("dense", "sparse", "fused", "reranked")
CASE_TYPES = ("keyword", "paraphrase", "multi_doc", "unanswerable")
DEFAULT_CASES = Path("data/eval/questions.jsonl")
# Seconds. Together they outlast a per-minute limit: a Cohere trial key allows 10 rerank calls a
# minute, and on a fast connection a full run spends them in about 5 seconds.
RETRY_WAITS = (10.0, 30.0, 30.0)
# Retried: rate limits, server errors (529 is Anthropic's "overloaded") and dropped connections
# (seen in practice: Cohere's TLS connection closing mid-handshake, ending a whole case).
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504, 529})
_TRANSIENT_TYPES = (
    httpx.TransportError,  # ConnectError, RemoteProtocolError, timeouts (Anthropic, Cohere)
    urllib3.exceptions.ProtocolError,  # Pinecone's REST client
    urllib3.exceptions.MaxRetryError,
    ConnectionError,
    TimeoutError,
)


class EvalSetError(ValueError):
    """The question set is malformed or does not match the indexed docs."""


@dataclass(frozen=True)
class EvalCase:
    id: str
    type: str
    question: str
    evidence: tuple[str, ...] = ()
    expect: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _plain(text: str) -> str:
    """Normalize answer text for `expect` checks: also drop markdown emphasis and code ticks."""
    return normalize(re.sub(r"[*`]", "", text))


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        where = f"{path}:{n}"
        try:
            row = json.loads(line)
            case = EvalCase(
                id=str(row["id"]),
                type=str(row["type"]),
                question=str(row["question"]),
                evidence=tuple(row.get("evidence", ())),
                expect=tuple(row.get("expect", ())),
            )
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            raise EvalSetError(f"{where}: {e!r}") from e
        if not all(isinstance(x, str) and x.strip() for x in case.evidence + case.expect):
            raise EvalSetError(f"{where}: evidence and expect must be lists of non-empty strings")
        if case.id in seen:
            raise EvalSetError(f"{where}: duplicate id {case.id!r}")
        if case.type not in CASE_TYPES:
            raise EvalSetError(f"{where}: type must be one of {CASE_TYPES}, got {case.type!r}")
        if case.answerable == (case.type == "unanswerable"):
            raise EvalSetError(f"{where}: unanswerable cases have no evidence; all others need some")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise EvalSetError(f"{path}: no cases")
    return cases


def missing_evidence(cases: Sequence[EvalCase], chunks: Sequence[Chunk]) -> list[str]:
    """Evidence phrases no chunk contains: a typo, an edited doc, or a phrase split by chunking."""
    texts = [normalize(c.text) for c in chunks]
    return [
        f"{case.id}: {phrase!r}"
        for case in cases
        for phrase in case.evidence
        if not any(normalize(phrase) in t for t in texts)
    ]


# ---- Ranking metrics ----------------------------------------------------------
def evidence_ranks(ranked: Sequence[ScoredChunk], case: EvalCase) -> list[int | None]:
    """For each evidence phrase, the 1-based position of the first chunk that contains it."""
    phrases = [normalize(p) for p in case.evidence]
    ranks: list[int | None] = [None] * len(phrases)
    for pos, item in enumerate(ranked, start=1):
        text = normalize(item.chunk.text)
        for i, phrase in enumerate(phrases):
            if ranks[i] is None and phrase in text:
                ranks[i] = pos
    return ranks


def first_rank(ranks: Sequence[int | None]) -> int | None:
    found = [r for r in ranks if r is not None]
    return min(found) if found else None


def hit_at(ranks: Sequence[int | None], k: int) -> bool:
    """Some evidence is in the top k."""
    r = first_rank(ranks)
    return r is not None and r <= k


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    """Share of the evidence phrases found in the top k (matters for multi-doc questions)."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def reciprocal_rank(ranks: Sequence[int | None]) -> float:
    r = first_rank(ranks)
    return 1.0 / r if r else 0.0


# ---- Results --------------------------------------------------------------------
@dataclass
class GenerationResult:
    answerable: bool | None = None  # False when Claude said the docs don't cover it
    flagged_gap: bool = False  # the answer ends with a "Not covered in the docs:" line
    verified: bool | None = None
    expected_found: bool | None = None  # None when the case lists no expected strings
    supported: int = 0
    weak: int = 0
    unsupported: int = 0
    unsupported_claims: list[str] = field(default_factory=list)
    answer: str = ""
    latency_ms: float | None = None
    error: str | None = None


@dataclass
class CaseResult:
    id: str
    type: str
    question: str
    answerable: bool
    evidence: list[str] = field(default_factory=list)
    ranked_ids: dict[str, list[str]] = field(default_factory=dict)  # stage -> chunk ids, best first
    evidence_ranks: dict[str, list[int | None]] = field(default_factory=dict)
    top_rerank_score: float | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    generations: list[GenerationResult] = field(default_factory=list)
    error: str | None = None


@dataclass
class EvalReport:
    config: dict
    cases: list[CaseResult]

    def to_dict(self) -> dict:
        return {
            "config": self.config,
            "summary": summarize(self),
            "cases": [asdict(c) for c in self.cases],
        }


# ---- Running ----------------------------------------------------------------------
def _status(exc: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_transient(exc: BaseException) -> bool:
    """True for an error worth retrying: a rate limit, a server-side 5xx, or a dropped connection.

    SDKs often wrap the transport error (anthropic.APIConnectionError around httpx.ConnectError),
    so the cause chain is checked too. Anything else, such as a 400 or a bad API key, is not.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _status(current) in TRANSIENT_STATUS or isinstance(current, _TRANSIENT_TYPES):
            return True
        current = current.__cause__ or current.__context__
    return False


def call_with_retry(fn: Callable, waits: Sequence[float] = RETRY_WAITS, sleep=time.sleep):
    """Call fn, retrying transient errors (see is_transient) after each wait in `waits`."""
    for wait in (*waits, None):
        try:
            return fn()
        except Exception as e:
            if wait is None or not is_transient(e):
                raise
            sleep(wait)


def run_eval(
    pipeline: HybridRAG,
    cases: Sequence[EvalCase],
    ks: Sequence[int] = (1, 3, 5),
    generate: bool = True,
    repeats: int = 1,
    progress: Callable[[int, CaseResult], None] | None = None,
    sleep=time.sleep,
) -> EvalReport:
    if not ks or min(ks) < 1:
        raise ValueError("ks must be positive integers")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    chunks = pipeline.store.all()
    if not chunks:
        raise EvalSetError("The chunk store is empty: run `hybrid-rag ingest` first.")
    missing = missing_evidence(cases, chunks)
    if missing:
        raise EvalSetError(
            "Evidence phrases not found in any indexed chunk (typo, edited doc, or split by chunking):\n  "
            + "\n  ".join(missing)
        )

    s = pipeline.settings
    ks = sorted(set(ks))
    depth = max(ks[-1], s.top_k)
    config = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "ks": ks,
        "generate": generate,
        "repeats": repeats if generate else 0,
        "corpus_chunks": len(chunks),
        "rerank_depth": depth,
        **{
            name: getattr(s, name)
            for name in (
                "top_k",
                "dense_k",
                "sparse_k",
                "rrf_k",
                "rrf_dense_weight",
                "rrf_sparse_weight",
                "rerank_candidates",
                "min_rerank_score",
                "chunk_size",
                "chunk_overlap",
                "embed_model",
                "rerank_model",
                "claude_model",
                "claude_effort",
            )
        },
    }

    results: list[CaseResult] = []
    for n, case in enumerate(cases, start=1):
        result = CaseResult(
            id=case.id,
            type=case.type,
            question=case.question,
            answerable=case.answerable,
            evidence=list(case.evidence),
        )
        try:
            trace = call_with_retry(partial(pipeline.retrieve, case.question, depth), sleep=sleep)
        except Exception as e:
            result.error = f"retrieval failed: {type(e).__name__}: {e}"
        else:
            _score_retrieval(result, case, trace)
            if generate:
                for _ in range(repeats):
                    result.generations.append(_generate(pipeline, case, trace, s.top_k, sleep))
        results.append(result)
        if progress:
            progress(n, result)
    return EvalReport(config=config, cases=results)


def _score_retrieval(result: CaseResult, case: EvalCase, trace: RetrievalTrace) -> None:
    for stage in STAGES:
        ranked = getattr(trace, stage)
        result.ranked_ids[stage] = [item.chunk.id for item in ranked]
        if case.answerable:
            result.evidence_ranks[stage] = evidence_ranks(ranked, case)
    result.top_rerank_score = round(trace.reranked[0].score, 4) if trace.reranked else None
    result.timings_ms = dict(trace.timings_ms)


def _generate(
    pipeline: HybridRAG, case: EvalCase, trace: RetrievalTrace, top_k: int, sleep
) -> GenerationResult:
    try:
        out = call_with_retry(partial(pipeline.answer_from_trace, case.question, trace, top_k), sleep=sleep)
    except Exception as e:  # one failed call must not lose the whole run
        return GenerationResult(error=f"{type(e).__name__}: {e}")
    r = out.result
    expected = None
    if case.expect and r.answerable:
        text = _plain(r.answer)
        expected = all(_plain(e) in text for e in case.expect)
    return GenerationResult(
        answerable=r.answerable,
        flagged_gap=normalize(GAP_PREFIX) in normalize(r.answer),
        verified=r.verified,
        expected_found=expected,
        supported=sum(c.status == "supported" for c in r.claims),
        weak=sum(c.status == "weak" for c in r.claims),
        unsupported=sum(c.status == "unsupported" for c in r.claims),
        unsupported_claims=[c.claim for c in r.claims if c.status == "unsupported"],
        answer=r.answer,
        latency_ms=trace.timings_ms.get("generate"),
    )


# ---- Summary ----------------------------------------------------------------------
def _frac(n: int, of: int) -> dict:
    return {"n": n, "of": of, "rate": round(n / of, 3) if of else None}


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def _median(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def _percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def summarize(report: EvalReport) -> dict:
    ks = report.config["ks"]
    ok = [c for c in report.cases if c.error is None]
    answerable = [c for c in ok if c.answerable]

    retrieval = {}
    for stage in STAGES:
        ranks = [c.evidence_ranks[stage] for c in answerable]
        row: dict = {f"hit@{k}": _frac(sum(hit_at(r, k) for r in ranks), len(ranks)) for k in ks}
        row |= {f"recall@{k}": _mean([recall_at(r, k) for r in ranks]) for k in ks}
        row["mrr"] = _mean([reciprocal_rank(r) for r in ranks])
        retrieval[stage] = row

    by_type = {}
    for case_type in CASE_TYPES:
        ranks = [c.evidence_ranks["reranked"] for c in answerable if c.type == case_type]
        if ranks:
            by_type[case_type] = {
                "hit@1": _frac(sum(hit_at(r, 1) for r in ranks), len(ranks)),
                "mrr": _mean([reciprocal_rank(r) for r in ranks]),
            }

    ans_scores = [c.top_rerank_score for c in answerable if c.top_rerank_score is not None]
    un_scores = [c.top_rerank_score for c in ok if not c.answerable and c.top_rerank_score is not None]
    rerank_scores = {
        "answerable_min": min(ans_scores, default=None),
        "answerable_median": _median(ans_scores),
        "unanswerable_max": max(un_scores, default=None),
        "unanswerable_median": _median(un_scores),
        "separable": bool(ans_scores and un_scores and max(un_scores) < min(ans_scores)),
    }

    latency = {}
    for stage in ("dense", "sparse", "rerank"):
        values = [c.timings_ms[stage] for c in ok if stage in c.timings_ms]
        latency[stage] = {"p50": _percentile(values, 0.5), "p95": _percentile(values, 0.95)}
    gen_ms = [g.latency_ms for c in ok for g in c.generations if g.latency_ms is not None]
    if gen_ms:
        latency["generate"] = {"p50": _percentile(gen_ms, 0.5), "p95": _percentile(gen_ms, 0.95)}

    return {
        "questions": len(report.cases),
        "answerable_scored": len(answerable),
        "retrieval_errors": len(report.cases) - len(ok),
        "retrieval": retrieval,
        "reranked_by_type": by_type,
        "top_rerank_score": rerank_scores,
        "generation": _summarize_generation(ok) if report.config["generate"] else None,
        "latency_ms": latency,
    }


def _summarize_generation(cases: Sequence[CaseResult]) -> dict:
    ans = [g for c in cases if c.answerable for g in c.generations if g.error is None]
    un = [g for c in cases if not c.answerable for g in c.generations if g.error is None]
    answered = [g for g in ans if g.answerable]
    with_expect = [g for g in answered if g.expected_found is not None]
    un_answered = [g for g in un if g.answerable]
    return {
        "answered_when_answerable": _frac(len(answered), len(ans)),
        "verified_of_answered": _frac(sum(bool(g.verified) for g in answered), len(answered)),
        "expected_found_of_answered": _frac(
            sum(bool(g.expected_found) for g in with_expect), len(with_expect)
        ),
        "unanswerable": {
            "abstained": _frac(sum(g.answerable is False for g in un), len(un)),
            "flagged_gap": _frac(sum(g.flagged_gap for g in un_answered), len(un)),
            "answered_without_gap_note": _frac(sum(not g.flagged_gap for g in un_answered), len(un)),
        },
        "claims": {
            status: sum(getattr(g, status) for g in ans + un)
            for status in ("supported", "weak", "unsupported")
        },
        "errors": sum(g.error is not None for c in cases for g in c.generations),
    }


# ---- Text report --------------------------------------------------------------------
def _fmt(f: dict) -> str:
    return "n/a" if not f["of"] else f"{f['rate']:.2f} ({f['n']}/{f['of']})"


def _num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


_METRIC = re.compile(r"(?:hit|recall)@([1-9][0-9]*)|mrr")


@dataclass(frozen=True)
class Minimum:
    """A floor for one retrieval score, such as fused recall@30 >= 0.9."""

    stage: str
    metric: str  # "mrr", "hit@K" or "recall@K"
    value: float

    @classmethod
    def parse(cls, text: str) -> "Minimum":
        """Read STAGE:METRIC=VALUE, e.g. "reranked:hit@1=0.9" or "fused:recall@30=0.85"."""
        target, _, value = text.partition("=")
        stage, _, metric = target.partition(":")
        stage, metric = stage.strip(), metric.strip().lower()
        if stage not in STAGES:
            raise ValueError(f"{text!r}: the stage must be one of {', '.join(STAGES)}")
        if not _METRIC.fullmatch(metric):
            raise ValueError(f"{text!r}: the metric must be mrr, hit@K or recall@K")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{text!r}: expected STAGE:METRIC=VALUE, e.g. reranked:hit@1=0.9") from None
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"{text!r}: the value must be between 0 and 1")
        return cls(stage, metric, number)

    @property
    def k(self) -> int | None:
        match = _METRIC.fullmatch(self.metric)
        return int(match.group(1)) if match and match.group(1) else None

    def __str__(self) -> str:
        return f"{self.stage}:{self.metric}={self.value}"


def check_thresholds(summary: dict, minimums: Sequence[Minimum]) -> list[str]:
    """Why the retrieval scores miss the given minimums, as messages; empty when they pass.

    A question whose retrieval failed is left out of every score, so any failure also fails the
    check: the scores would describe fewer questions than the set holds.
    """
    failures = []
    if summary["retrieval_errors"]:
        failures.append(
            f"{summary['retrieval_errors']} question(s) failed to retrieve; scores are incomplete"
        )
    if not summary["answerable_scored"]:
        failures.append("no answerable question was scored")
        return failures
    for m in minimums:
        cell = summary["retrieval"][m.stage].get(m.metric)
        if cell is None:
            failures.append(f"{m.stage} {m.metric} was not computed: add {m.k} to --k")
            continue
        actual = cell["rate"] if isinstance(cell, dict) else cell
        if actual is None or actual < m.value:
            shown = f"{cell['n']}/{cell['of']} ({cell['rate']})" if isinstance(cell, dict) else str(actual)
            failures.append(f"{m.stage} {m.metric} is {shown}, below {m.value}")
    return failures


def format_report(report: EvalReport, summary: dict | None = None) -> str:
    summary = summary or summarize(report)
    cfg = report.config
    ks = cfg["ks"]
    kmax = ks[-1]
    n_ans = sum(c.answerable for c in report.cases)
    lines = [
        f"Eval: {len(report.cases)} questions ({n_ans} answerable, {len(report.cases) - n_ans} unanswerable)"
        f" over {cfg['corpus_chunks']} chunks",
        f"top_k={cfg['top_k']}  rerank depth={cfg['rerank_depth']}  rrf_k={cfg['rrf_k']}"
        f"  rrf weights dense={cfg.get('rrf_dense_weight', 1.0):g}"
        f" sparse={cfg.get('rrf_sparse_weight', 1.0):g}"
        f"  dense_k={cfg['dense_k']}  sparse_k={cfg['sparse_k']}  candidates={cfg['rerank_candidates']}",
    ]
    if cfg["corpus_chunks"] <= max(cfg["dense_k"], cfg["rerank_candidates"]):
        lines.append(
            f"Note: the corpus ({cfg['corpus_chunks']} chunks) is no bigger than dense_k or the rerank"
            " candidates, so recall at large k says little; read hit@1, hit@3 and MRR."
        )
    if summary["retrieval_errors"]:
        lines.append(f"Retrieval errors: {summary['retrieval_errors']} question(s) skipped (see below).")

    lines += ["", f"Retrieval ({summary['answerable_scored']} answerable questions)"]
    header = f"  {'stage':<10}" + "".join(f"{'hit@' + str(k):<15}" for k in ks)
    lines.append(header + f"{'recall@' + str(kmax):<11}MRR")
    for stage, row in summary["retrieval"].items():
        cells = "".join(f"{_fmt(row[f'hit@{k}']):<15}" for k in ks)
        lines.append(f"  {stage:<10}{cells}{_num(row[f'recall@{kmax}']):<11}{_num(row['mrr'])}")
    if summary["reranked_by_type"]:
        parts = [
            f"{t} hit@1 {v['hit@1']['n']}/{v['hit@1']['of']} MRR {_num(v['mrr'])}"
            for t, v in summary["reranked_by_type"].items()
        ]
        lines.append("  reranked by type: " + " | ".join(parts))

    sc = summary["top_rerank_score"]
    lines += [
        "",
        f"Top rerank score: answerable min {_num(sc['answerable_min'])},"
        f" median {_num(sc['answerable_median'])}"
        f" | unanswerable max {_num(sc['unanswerable_max'])}, median {_num(sc['unanswerable_median'])}",
    ]
    if sc["separable"]:
        lines.append(
            f"  -> on this set, MIN_RERANK_SCORE between {_num(sc['unanswerable_max'])} and"
            f" {_num(sc['answerable_min'])} would drop every chunk for the unanswerable questions"
            " and keep the top chunk of every answerable one."
        )
    elif sc["answerable_min"] is not None and sc["unanswerable_max"] is not None:
        lines.append("  -> the scores overlap: no single MIN_RERANK_SCORE separates them on this set.")

    gen = summary["generation"]
    if gen is not None:
        un = gen["unanswerable"]
        c = gen["claims"]
        lines += [
            "",
            f"Generation ({cfg['claude_model']}, {cfg['repeats']} run(s) per question)",
            f"  answered (answerable questions)    {_fmt(gen['answered_when_answerable'])}",
            f"  verified (of those answered)       {_fmt(gen['verified_of_answered'])}",
            f"  expected facts in the answer       {_fmt(gen['expected_found_of_answered'])}",
            f"  unanswerable: abstained {_fmt(un['abstained'])}, flagged the gap {_fmt(un['flagged_gap'])},"
            f" answered without a gap note {_fmt(un['answered_without_gap_note'])}",
            f"  claims: {c['supported']} supported, {c['weak']} weak, {c['unsupported']} unsupported;"
            f" generation errors: {gen['errors']}",
            "  With about 20 questions, one changed answer moves a rate by about 5 points;"
            " use --repeats to see run-to-run variance.",
        ]

    lat = summary["latency_ms"]
    lines += [
        "",
        "Latency ms (p50/p95): "
        + "  ".join(f"{k} {_num(v['p50'], 0)}/{_num(v['p95'], 0)}" for k, v in lat.items()),
    ]

    issues = [(c.id, msg) for c in report.cases for msg in _case_issues(c, cfg["top_k"])]
    if issues:
        width = max(len(i) for i, _ in issues)
        lines += ["", "Needs a look:"] + [f"  {i:<{width}}  {msg}" for i, msg in issues]
    return "\n".join(lines)


def _case_issues(c: CaseResult, top_k: int) -> list[str]:
    if c.error:
        return [c.error]
    issues = []
    if c.answerable:
        ranks = c.evidence_ranks["reranked"]
        best = first_rank(ranks)
        if best != 1:
            others = ", ".join(
                f"{s} {first_rank(c.evidence_ranks[s]) or '-'}" for s in ("dense", "sparse", "fused")
            )
            issues.append(f"first evidence at reranked rank {best or '-'} ({others})")
        unseen = [c.evidence[i] for i, r in enumerate(ranks) if r is None or r > top_k]
        if unseen:
            issues.append(f"evidence not sent to Claude (outside top_k={top_k}): {unseen}")

    runs = len(c.generations)

    def note(n: int) -> str:
        return f" ({n}/{runs} runs)" if runs > 1 else ""

    errors = [g for g in c.generations if g.error]
    if errors:
        issues.append(f"generation error{note(len(errors))}: {errors[0].error[:150]}")
    good = [g for g in c.generations if not g.error]
    if c.answerable:
        abstained = [g for g in good if g.answerable is False]
        if abstained:
            issues.append(f"said not found although the docs cover it{note(len(abstained))}")
        lacking = [g for g in good if g.expected_found is False]
        if lacking:
            issues.append(f"answer lacks an expected string{note(len(lacking))}")
    else:
        plain = [g for g in good if g.answerable and not g.flagged_gap]
        if plain:
            issues.append(f"answered without saying the docs don't cover it{note(len(plain))}")
    unverified = [g for g in good if g.answerable and not g.verified]
    if unverified:
        claim = unverified[0].unsupported_claims[:1]
        issues.append(f"not verified{note(len(unverified))}: unsupported {claim}")
    return issues

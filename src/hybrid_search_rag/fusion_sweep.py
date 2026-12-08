"""Offline RRF sweep (`hybrid-rag fusion-sweep`): no API calls.

`hybrid-rag eval --out report.json` saves each question's dense and sparse rankings. This module
re-fuses them under other weights and rrf_k values and scores the fused stage, using chunk texts
from the local chunk store to find the evidence.

Only the fused stage is scored. The reranker is not re-run, so a row shows which chunks would
reach the reranker and how high, not the final order. Before reporting anything the sweep
re-fuses at the report's own settings and checks that it reproduces the saved fused ranking and
evidence ranks; a stale report or a changed chunk store fails that check instead of producing
numbers that look plausible.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .evaluation import (
    CASE_TYPES,
    EvalCase,
    evidence_ranks,
    hit_at,
    recall_at,
    reciprocal_rank,
)
from .fusion import reciprocal_rank_fusion
from .models import Chunk, ScoredChunk

DEFAULT_SPARSE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


class SweepError(ValueError):
    """The report cannot be re-fused faithfully (stale report, changed chunk store, bad input)."""


@dataclass(frozen=True)
class SweepRow:
    dense_weight: float
    sparse_weight: float
    rrf_k: int
    hits: dict[int, int]  # k -> questions with evidence in the fused top k
    questions: int
    recall_candidates: float  # mean share of evidence among the chunks sent to the reranker
    mrr: float
    mrr_by_type: dict[str, float]


def report_settings(config: Mapping) -> tuple[float, float, int, int]:
    """(dense weight, sparse weight, rrf_k, candidates) the report was made with.

    Reports from before the weights were configurable have no weight keys; they used 1.0 / 1.0.
    """
    return (
        float(config.get("rrf_dense_weight", 1.0)),
        float(config.get("rrf_sparse_weight", 1.0)),
        int(config["rrf_k"]),
        int(config["rerank_candidates"]),
    )


def _usable_cases(report: Mapping) -> list[dict]:
    cases = [c for c in report.get("cases", []) if c.get("error") is None]
    if not cases:
        raise SweepError("the report has no questions without retrieval errors")
    for c in cases:
        if not {"dense", "sparse", "fused"} <= set(c.get("ranked_ids", {})):
            raise SweepError(f"{c.get('id')}: the report has no dense/sparse/fused rankings")
    return cases


def _case(c: Mapping) -> EvalCase:
    return EvalCase(c["id"], c["type"], c["question"], evidence=tuple(c.get("evidence", ())))


def refuse(
    case: Mapping,
    chunks: Mapping[str, Chunk],
    dense_weight: float,
    sparse_weight: float,
    rrf_k: int,
    limit: int,
) -> list[ScoredChunk]:
    lists = [
        [ScoredChunk(chunks[cid], 0.0, rank) for rank, cid in enumerate(case["ranked_ids"][stage], start=1)]
        for stage in ("dense", "sparse")
    ]
    return reciprocal_rank_fusion(lists, k=rrf_k, weights=[dense_weight, sparse_weight], limit=limit)


def check_report(report: Mapping, chunks: Mapping[str, Chunk]) -> None:
    """Raise SweepError unless re-fusing at the report's settings reproduces its fused stage."""
    cases = _usable_cases(report)
    missing = sorted(
        {cid for c in cases for stage in ("dense", "sparse") for cid in c["ranked_ids"][stage]} - set(chunks)
    )
    if missing:
        raise SweepError(
            f"{len(missing)} chunk id(s) in the report are not in the chunk store (e.g. {missing[0]}); "
            "the index changed since the report was made, so re-run `hybrid-rag eval --out`"
        )
    dense_w, sparse_w, rrf_k, limit = report_settings(report["config"])
    for c in cases:
        fused = refuse(c, chunks, dense_w, sparse_w, rrf_k, limit)
        if [f.chunk.id for f in fused] != c["ranked_ids"]["fused"]:
            raise SweepError(
                f"{c['id']}: re-fusing at the report's settings does not reproduce its fused ranking; "
                "the report is stale or was made with other fusion code"
            )
        if c["answerable"] and evidence_ranks(fused, _case(c)) != c["evidence_ranks"]["fused"]:
            raise SweepError(
                f"{c['id']}: evidence ranks differ from the report; a doc or chunk changed since it was "
                "made, so re-run `hybrid-rag eval --out`"
            )


def sweep(
    report: Mapping,
    chunks: Mapping[str, Chunk],
    sparse_weights: Sequence[float] = DEFAULT_SPARSE_WEIGHTS,
    rrf_ks: Sequence[int] | None = None,
    ks: Sequence[int] = (1, 3, 5),
) -> list[SweepRow]:
    """Score the fused stage for each (sparse weight, rrf_k), with the dense weight held at 1.0.

    RRF order depends only on the ratio of the weights, so holding one at 1.0 loses nothing.
    """
    if not sparse_weights or any(w < 0 for w in sparse_weights):
        raise SweepError("sparse weights must be one or more numbers >= 0")
    check_report(report, chunks)
    _, _, report_k, limit = report_settings(report["config"])
    rrf_ks = list(rrf_ks or [report_k])
    if any(k <= 0 for k in rrf_ks):
        raise SweepError("rrf_k values must be positive")
    answerable = [c for c in _usable_cases(report) if c["answerable"]]
    if not answerable:
        raise SweepError("the report has no answerable questions to score")

    rows = []
    for rrf_k in rrf_ks:
        for sparse_w in sparse_weights:
            ranks = {
                c["id"]: evidence_ranks(refuse(c, chunks, 1.0, sparse_w, rrf_k, limit), _case(c))
                for c in answerable
            }
            by_type = {
                t: sum(reciprocal_rank(ranks[c["id"]]) for c in group) / len(group)
                for t in CASE_TYPES
                if (group := [c for c in answerable if c["type"] == t])
            }
            rows.append(
                SweepRow(
                    dense_weight=1.0,
                    sparse_weight=sparse_w,
                    rrf_k=rrf_k,
                    hits={k: sum(hit_at(r, k) for r in ranks.values()) for k in ks},
                    questions=len(answerable),
                    recall_candidates=sum(recall_at(r, limit) for r in ranks.values()) / len(ranks),
                    mrr=sum(reciprocal_rank(r) for r in ranks.values()) / len(ranks),
                    mrr_by_type=by_type,
                )
            )
    return rows


def _is_current(row: SweepRow, config: Mapping) -> bool:
    dense_w, sparse_w, rrf_k, _ = report_settings(config)
    return row.rrf_k == rrf_k and dense_w > 0 and abs(row.sparse_weight - sparse_w / dense_w) < 1e-9


def format_sweep(rows: Sequence[SweepRow], report: Mapping, source: str = "the report") -> str:
    cfg = report["config"]
    dense_w, sparse_w, rrf_k, limit = report_settings(cfg)
    ks = sorted(rows[0].hits) if rows else []
    types = [t for t in CASE_TYPES if rows and t in rows[0].mrr_by_type]
    n = rows[0].questions if rows else 0
    lines = [
        f"Fusion sweep: {n} answerable questions from {source} ({cfg['corpus_chunks']} chunks).",
        f"The report used rrf_k={rrf_k}, dense weight {dense_w:g}, sparse weight {sparse_w:g}"
        f" ({limit} candidates to the reranker). Re-fusing at those settings reproduces its fused stage.",
        "Fused stage only: the reranker is not re-run. Dense weight is held at 1; only the ratio matters.",
    ]
    if cfg["corpus_chunks"] <= limit:
        lines.append(
            f"Note: the corpus ({cfg['corpus_chunks']} chunks) fits in the {limit} candidates, so every"
            " chunk reaches the reranker and recall@candidates is 1.00 in every row."
        )
    lines.append("")
    head = f"  {'sparse w':<10}{'rrf_k':<7}" + "".join(f"{'hit@' + str(k):<9}" for k in ks)
    head += f"{'recall@' + str(limit):<11}{'MRR':<7}" + "".join(f"{'MRR ' + t:<16}" for t in types)
    lines.append(head.rstrip())
    for row in rows:
        mark = "*" if _is_current(row, cfg) else " "
        line = f"{mark} {row.sparse_weight:<10g}{row.rrf_k:<7}"
        line += "".join(f"{f'{row.hits[k]}/{row.questions}':<9}" for k in ks)
        line += f"{row.recall_candidates:<11.2f}{row.mrr:<7.2f}"
        line += "".join(f"{row.mrr_by_type[t]:<16.2f}" for t in types)
        lines.append(line.rstrip())
    lines += [
        "",
        "* = the report's own setting. Sparse weight 0 is dense alone.",
        "Read the per-type columns: a lower sparse weight usually helps paraphrases and costs exact-term",
        "(keyword) questions. With few questions, one question moves MRR a lot; don't tune on a small set.",
    ]
    return "\n".join(lines)

"""Step 03: Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over result lists r of  weight_r / (k + rank_r(d)),  rank is 1-based.
Only ranks are used, so cosine similarities and BM25 scores never need to be normalized.
"""

from collections.abc import Sequence

from .models import ScoredChunk


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[ScoredChunk]:
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must have one entry per result list")

    fused: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    first_seen: dict[str, int] = {}
    for weight, results in zip(weights, result_lists, strict=True):
        seen_here: set[str] = set()
        for position, item in enumerate(results, start=1):
            cid = item.chunk.id
            if cid in seen_here:  # a list should not vote twice for the same chunk
                continue
            seen_here.add(cid)
            fused[cid] = fused.get(cid, 0.0) + weight / (k + position)
            chunks.setdefault(cid, item)
            first_seen.setdefault(cid, len(first_seen))

    ordered = sorted(fused, key=lambda cid: (-fused[cid], first_seen[cid]))
    if limit is not None:
        ordered = ordered[:limit]
    return [
        ScoredChunk(chunk=chunks[cid].chunk, score=fused[cid], rank=i)
        for i, cid in enumerate(ordered, start=1)
    ]

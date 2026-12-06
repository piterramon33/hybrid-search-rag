import pytest

from hybrid_search_rag.fusion import reciprocal_rank_fusion
from hybrid_search_rag.models import Chunk, ScoredChunk


def sc(cid: str, rank: int) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(cid, "s.md", "T", "", 0, cid), score=0.0, rank=rank)


def ranked(*ids: str) -> list[ScoredChunk]:
    return [sc(cid, i) for i, cid in enumerate(ids, start=1)]


def test_rrf_scores_match_formula():
    fused = reciprocal_rank_fusion([ranked("a", "b"), ranked("b", "c")], k=60)
    scores = {f.chunk.id: f.score for f in fused}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert [f.chunk.id for f in fused] == ["b", "a", "c"]
    assert [f.rank for f in fused] == [1, 2, 3]


def test_doc_found_by_both_retrievers_beats_single_top_hit():
    dense = ranked("x", "shared")
    sparse = ranked("y", "shared")
    assert reciprocal_rank_fusion([dense, sparse])[0].chunk.id == "shared"


def test_weights_and_limit():
    fused = reciprocal_rank_fusion([ranked("a"), ranked("b")], weights=[1.0, 2.0], limit=1)
    assert [f.chunk.id for f in fused] == ["b"]


def test_duplicates_in_one_list_vote_once():
    fused = reciprocal_rank_fusion([[sc("a", 1), sc("a", 2)]], k=60)
    assert fused[0].score == pytest.approx(1 / 61)


def test_empty_and_invalid_inputs():
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranked("a")], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranked("a")], weights=[1, 2])

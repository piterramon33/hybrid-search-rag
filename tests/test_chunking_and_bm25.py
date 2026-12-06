from hybrid_search_rag.chunking import chunk_corpus, split_document
from hybrid_search_rag.sparse import BM25Retriever, tokenize
from hybrid_search_rag.store import ChunkStore

from .conftest import SAMPLE_DOCS


def test_chunk_ids_are_deterministic_and_unique():
    first = chunk_corpus(SAMPLE_DOCS, 400, 80)
    second = chunk_corpus(SAMPLE_DOCS, 400, 80)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_chunks_carry_title_and_section():
    text = "# Runbook\n\nIntro text.\n\n## Rollback\n\n" + ("Run shipit rollback now. " * 30)
    chunks = split_document("runbook.md", text, chunk_size=200, chunk_overlap=20)
    assert all(c.title == "Runbook" for c in chunks)
    assert chunks[-1].section == "Rollback"
    assert all(c.text in text for c in chunks)


def test_store_roundtrip(tmp_path):
    chunks = chunk_corpus(SAMPLE_DOCS)
    store = ChunkStore(tmp_path / "c.jsonl")
    store.replace_all(chunks)
    reloaded = ChunkStore(tmp_path / "c.jsonl")
    assert reloaded.ids() == {c.id for c in chunks}
    assert reloaded.get(chunks[0].id) == chunks[0]


def test_tokenize_drops_stopwords_and_splits_codes():
    assert tokenize("What is ERR-4031?") == ["err", "4031"]


def test_bm25_finds_exact_identifier():
    bm25 = BM25Retriever(chunk_corpus(SAMPLE_DOCS))
    hits = bm25.search("ERR-4031", k=3)
    assert hits and hits[0].chunk.source == "billing-service.md"
    assert "ERR-4031" in hits[0].chunk.text
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_no_match_and_empty_index():
    assert BM25Retriever(chunk_corpus(SAMPLE_DOCS)).search("zzzqqq", k=5) == []
    assert BM25Retriever([]).search("anything", k=5) == []

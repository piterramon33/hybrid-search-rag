"""Offline fakes for Pinecone, Cohere and Claude so the whole pipeline runs without API keys."""

import shutil
from pathlib import Path

import pytest

from hybrid_search_rag.config import Settings
from hybrid_search_rag.models import AnswerBlock, Chunk, Citation, RawAnswer, ScoredChunk
from hybrid_search_rag.pipeline import HybridRAG
from hybrid_search_rag.sparse import tokenize
from hybrid_search_rag.store import ChunkStore

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


class FakeDense:
    """Stands in for Pinecone: ranks by token overlap (Jaccard), records upserts and deletes."""

    def __init__(self, store: ChunkStore):
        self.store = store
        self.vectors: dict[str, Chunk] = {}
        self.upsert_calls = 0

    def ensure_index(self) -> None:
        pass

    def upsert(self, chunks: list[Chunk]) -> None:
        self.upsert_calls += 1
        for c in chunks:
            self.vectors[c.id] = c

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self.vectors.pop(i, None)

    def list_ids(self) -> set[str]:
        return set(self.vectors)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        q = set(tokenize(query))
        scored = []
        for c in self.vectors.values():
            t = set(tokenize(c.text))
            score = len(q & t) / (len(q | t) or 1)
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        return [ScoredChunk(chunk=c, score=s, rank=i) for i, (s, c) in enumerate(scored[:k], start=1)]


class FakeReranker:
    def rerank(self, query, candidates, top_k, min_score=0.0):
        return [
            ScoredChunk(chunk=c.chunk, score=1.0 / c.rank, rank=i)
            for i, c in enumerate(candidates[:top_k], 1)
        ]


class FakeGenerator:
    """Answers with the first sentence of the top chunk, cited exactly, like Claude's citations API."""

    def __init__(self):
        self.calls: list[tuple[str, list[ScoredChunk]]] = []

    def generate(self, question, chunks):
        self.calls.append((question, chunks))
        if not chunks:
            return RawAnswer(
                blocks=[AnswerBlock("I couldn't find this in the internal docs.")],
                model="fake",
                stop_reason="no_context",
            )
        text = chunks[0].chunk.text
        body_start = text.find("\n\n") + 2 if "\n\n" in text else 0
        end = text.find(".", body_start) + 1 or len(text)
        cited = text[body_start:end]
        return RawAnswer(
            blocks=[
                AnswerBlock("According to the docs: "),
                AnswerBlock(cited, [Citation(0, cited, body_start, end)]),
            ],
            model="fake",
            stop_reason="end_turn",
        )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    shutil.copytree(SAMPLE_DOCS, docs)
    return Settings(
        _env_file=None,
        docs_dir=docs,
        chunk_store_path=tmp_path / "chunks.jsonl",
        top_k=4,
        rag_api_key=None,
        allow_unauthenticated=True,  # tests exercise the routes without a key unless they set one
    )


@pytest.fixture
def pipeline(settings: Settings) -> HybridRAG:
    store = ChunkStore(settings.chunk_store_path)
    return HybridRAG(
        settings=settings,
        store=store,
        dense=FakeDense(store),
        reranker=FakeReranker(),
        generator=FakeGenerator(),
    )

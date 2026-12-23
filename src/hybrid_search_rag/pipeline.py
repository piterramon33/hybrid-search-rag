"""Wires the five steps together: ingest, BM25, RRF, rerank, generate + verify."""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

from .chunking import chunk_corpus
from .config import Settings
from .fusion import reciprocal_rank_fusion
from .models import Chunk, RawAnswer, ScoredChunk, VerifiedAnswer
from .sparse import BM25Retriever
from .store import ChunkStore
from .verification import verify_answer

log = logging.getLogger(__name__)


class DenseIndex(Protocol):
    def ensure_index(self) -> None: ...
    def upsert(self, chunks: list[Chunk]) -> None: ...
    def delete(self, ids: list[str]) -> None: ...
    def search(self, query: str, k: int) -> list[ScoredChunk]: ...
    def list_ids(self) -> set[str]: ...


class IndexOutOfDate(RuntimeError):
    """The docs have chunks that the vector index does not hold, so dense search cannot find them."""


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int, min_score: float = 0.0
    ) -> list[ScoredChunk]: ...


class Generator(Protocol):
    def generate(self, question: str, chunks: list[ScoredChunk]) -> RawAnswer: ...


@dataclass
class IngestStats:
    documents: int
    chunks: int
    upserted: int
    deleted: int
    seconds: float


@dataclass
class IndexCheck:
    documents: int
    chunks: int
    not_in_docs: int  # vectors in the namespace that no current chunk has; search skips them
    seconds: float


@dataclass
class RetrievalTrace:
    dense: list[ScoredChunk] = field(default_factory=list)
    sparse: list[ScoredChunk] = field(default_factory=list)
    fused: list[ScoredChunk] = field(default_factory=list)
    reranked: list[ScoredChunk] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class QueryResult:
    result: VerifiedAnswer
    sources: list[ScoredChunk]
    trace: RetrievalTrace


class HybridRAG:
    def __init__(
        self,
        settings: Settings,
        store: ChunkStore,
        dense: DenseIndex,
        reranker: Reranker,
        generator: Generator,
    ):
        self.settings = settings
        self.store = store
        self.dense = dense
        self.reranker = reranker
        self.generator = generator
        self.bm25 = BM25Retriever(store.all())
        self._ingest_lock = threading.Lock()

    # ---- Steps 01 + 02 -------------------------------------------------
    def ingest(self, force: bool = False) -> IngestStats:
        """Re-chunk the docs folder. Only new or changed chunks are embedded unless force=True."""
        with self._ingest_lock:
            started = time.perf_counter()
            chunks = chunk_corpus(
                self.settings.docs_dir, self.settings.chunk_size, self.settings.chunk_overlap
            )
            old_ids = self.store.ids()
            new_ids = {c.id for c in chunks}
            to_upsert = chunks if force else [c for c in chunks if c.id not in old_ids]
            stale = sorted(old_ids - new_ids)

            self.dense.ensure_index()
            self.dense.upsert(to_upsert)  # unchanged chunks keep their vectors
            if stale:
                self.dense.delete(stale)
            self.store.replace_all(chunks)
            self.bm25.build(self.store.all())

            stats = IngestStats(
                documents=len({c.source for c in chunks}),
                chunks=len(chunks),
                upserted=len(to_upsert),
                deleted=len(stale),
                seconds=round(time.perf_counter() - started, 2),
            )
            log.info("ingest done: %s", stats)
            return stats

    def load_existing_index(self) -> IndexCheck:
        """Rebuild the local chunk store from the docs, for a namespace another machine already filled.

        Nothing is embedded, written or deleted in the vector index. Raises IndexOutOfDate when any
        chunk is missing from it, since dense search could never return that chunk.
        """
        with self._ingest_lock:
            started = time.perf_counter()
            s = self.settings
            chunks = chunk_corpus(s.docs_dir, s.chunk_size, s.chunk_overlap)
            present = self.dense.list_ids()
            missing = [c for c in chunks if c.id not in present]
            if missing:
                sources = sorted({c.source for c in missing})
                raise IndexOutOfDate(
                    f"{len(missing)} of {len(chunks)} chunks are not in namespace '{s.pinecone_namespace}' "
                    f"(from {len(sources)} docs, such as {', '.join(sources[:3])}). Run `hybrid-rag ingest` "
                    "on these docs, or check DOCS_DIR and PINECONE_NAMESPACE."
                )
            self.store.replace_all(chunks)
            self.bm25.build(self.store.all())
            return IndexCheck(
                documents=len({c.source for c in chunks}),
                chunks=len(chunks),
                not_in_docs=len(present - {c.id for c in chunks}),
                seconds=round(time.perf_counter() - started, 2),
            )

    # ---- Steps 03 + 04 -------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> RetrievalTrace:
        s = self.settings
        trace = RetrievalTrace()

        t = time.perf_counter()
        trace.dense = self.dense.search(question, s.dense_k)
        trace.timings_ms["dense"] = _ms(t)

        t = time.perf_counter()
        trace.sparse = self.bm25.search(question, s.sparse_k)
        trace.timings_ms["sparse"] = _ms(t)

        trace.fused = reciprocal_rank_fusion(
            [trace.dense, trace.sparse],
            k=s.rrf_k,
            weights=[s.rrf_dense_weight, s.rrf_sparse_weight],
            limit=s.rerank_candidates,
        )

        t = time.perf_counter()
        trace.reranked = self.reranker.rerank(
            question, trace.fused, top_k=top_k or s.top_k, min_score=s.min_rerank_score
        )
        trace.timings_ms["rerank"] = _ms(t)
        return trace

    # ---- Step 05 -------------------------------------------------------
    def answer(self, question: str, top_k: int | None = None) -> QueryResult:
        return self.answer_from_trace(question, self.retrieve(question, top_k))

    def answer_from_trace(
        self, question: str, trace: RetrievalTrace, top_k: int | None = None
    ) -> QueryResult:
        """Generate and verify from an existing retrieval. `top_k` trims a deeper rerank (used by eval)."""
        sources = trace.reranked if top_k is None else trace.reranked[:top_k]
        t = time.perf_counter()
        raw = self.generator.generate(question, sources)
        trace.timings_ms["generate"] = _ms(t)
        verified = verify_answer(
            raw,
            sources,
            min_overlap=self.settings.min_support_overlap,
            drop_unsupported=self.settings.drop_unsupported_claims,
        )
        return QueryResult(result=verified, sources=sources, trace=trace)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class NoGenerator:
    """Stands in for Claude in a pipeline built only to retrieve, so no Claude client is made."""

    def generate(self, question, sources):
        raise RuntimeError("this pipeline was built without a generator (retrieval only)")


def build_pipeline(settings: Settings, generate: bool = True) -> HybridRAG:
    """Production wiring with the real Pinecone, Cohere and Claude clients.

    generate=False leaves Claude out, for retrieval-only work that has no Anthropic credentials.
    """
    from .dense import PineconeRetriever
    from .generation import ClaudeGenerator
    from .rerank import CohereReranker

    store = ChunkStore(settings.chunk_store_path)
    return HybridRAG(
        settings=settings,
        store=store,
        dense=PineconeRetriever(settings, store),
        reranker=CohereReranker(settings.cohere_api_key, settings.rerank_model),
        generator=ClaudeGenerator(settings) if generate else NoGenerator(),
    )

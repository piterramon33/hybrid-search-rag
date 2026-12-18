"""FastAPI service: POST /ingest, POST /search, POST /query, GET /health."""

import hmac
import logging
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import NO_API_KEY, ConfigError, Settings, auth_unconfigured, get_settings
from .generation import GenerationRefused
from .models import ScoredChunk
from .pipeline import HybridRAG, build_pipeline
from .ratelimit import RateLimiter, retry_after

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hybrid_search_rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail at startup, loudly, rather than serve /ingest, /search and /query to anyone.
    # require_api_key enforces the same rule per request, in case lifespan events are off.
    settings = app.dependency_overrides.get(get_settings, get_settings)()
    if auth_unconfigured(settings):
        log.error(NO_API_KEY)
        raise RuntimeError(NO_API_KEY)
    yield


app = FastAPI(
    title="Hybrid Search RAG",
    version="0.1.0",
    description="Pinecone + BM25 retrieval, reciprocal rank fusion, Cohere rerank, "
    "and Claude answers whose citations are verified against the sources.",
    lifespan=lifespan,
)


@app.exception_handler(ConfigError)
def config_error(_request: Request, exc: ConfigError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"Service not configured: {exc}"})


@lru_cache
def get_pipeline() -> HybridRAG:
    return build_pipeline(get_settings())


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    expected = settings.rag_api_key
    if expected:
        if not (x_api_key and hmac.compare_digest(x_api_key, expected)):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    elif not settings.allow_unauthenticated:
        raise HTTPException(status_code=503, detail=NO_API_KEY)


@lru_cache
def get_rate_limiter() -> RateLimiter:
    settings = get_settings()
    return RateLimiter([(settings.rate_limit_per_minute, 60.0), (settings.rate_limit_per_day, 86400.0)])


def check_rate_limit(limiter: Annotated[RateLimiter, Depends(get_rate_limiter)]) -> None:
    # Runs after require_api_key, so a request without a valid key never uses up the budget.
    wait = limiter.acquire()
    if wait is not None:
        log.warning("Rate limit reached; refusing a request for %.0f s", wait)
        raise HTTPException(
            status_code=429,
            detail="Request limit reached, retry later",
            headers={"Retry-After": retry_after(wait)},
        )


Pipeline = Annotated[HybridRAG, Depends(get_pipeline)]
Protected = [Depends(require_api_key), Depends(check_rate_limit)]


# ---- Schemas ---------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    debug: bool = False


class SourceOut(BaseModel):
    number: int
    chunk_id: str
    source: str
    title: str
    section: str
    score: float
    text: str


class CitationOut(BaseModel):
    source_number: int
    chunk_id: str | None
    cited_text: str
    valid: bool
    reason: str


class ClaimOut(BaseModel):
    claim: str
    status: str
    overlap: float
    citations: list[CitationOut]


class HitOut(BaseModel):
    rank: int
    chunk_id: str
    source: str
    score: float


class TraceOut(BaseModel):
    dense: list[HitOut]
    sparse: list[HitOut]
    fused: list[HitOut]
    reranked: list[HitOut]
    timings_ms: dict[str, float]


class QueryResponse(BaseModel):
    answer: str
    answerable: bool
    verified: bool
    unsupported_claims: int
    claims: list[ClaimOut]
    sources: list[SourceOut]
    model: str
    trace: TraceOut | None = None


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchResponse(BaseModel):
    results: list[SourceOut]
    trace: TraceOut


class IngestRequest(BaseModel):
    force: bool = False


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    upserted: int
    deleted: int
    seconds: float


# ---- Helpers ---------------------------------------------------------------
def _sources(items: list[ScoredChunk]) -> list[SourceOut]:
    return [
        SourceOut(
            number=i,
            chunk_id=s.chunk.id,
            source=s.chunk.source,
            title=s.chunk.title,
            section=s.chunk.section,
            score=round(s.score, 4),
            text=s.chunk.text,
        )
        for i, s in enumerate(items, start=1)
    ]


def _hits(items: list[ScoredChunk]) -> list[HitOut]:
    return [
        HitOut(rank=s.rank, chunk_id=s.chunk.id, source=s.chunk.source, score=round(s.score, 5))
        for s in items
    ]


def _trace(trace) -> TraceOut:
    return TraceOut(
        dense=_hits(trace.dense),
        sparse=_hits(trace.sparse),
        fused=_hits(trace.fused),
        reranked=_hits(trace.reranked),
        timings_ms=trace.timings_ms,
    )


# ---- Routes ----------------------------------------------------------------
@app.get("/health")
def health(pipeline: Pipeline) -> dict:
    return {"status": "ok", "chunks_indexed": len(pipeline.store)}


@app.post("/ingest", response_model=IngestResponse, dependencies=Protected)
def ingest(pipeline: Pipeline, body: IngestRequest | None = None) -> IngestResponse:
    # Ingests only the configured DOCS_DIR: the API never takes a filesystem path.
    try:
        stats = pipeline.ingest(force=bool(body and body.force))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(**stats.__dict__)


@app.post("/search", response_model=SearchResponse, dependencies=Protected)
def search(req: SearchRequest, pipeline: Pipeline) -> SearchResponse:
    trace = pipeline.retrieve(req.question, req.top_k)
    return SearchResponse(results=_sources(trace.reranked), trace=_trace(trace))


@app.post("/query", response_model=QueryResponse, dependencies=Protected)
def query(req: QueryRequest, pipeline: Pipeline) -> QueryResponse:
    if len(pipeline.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. Call POST /ingest first.")
    try:
        out = pipeline.answer(req.question, req.top_k)
    except GenerationRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Claude rate limit reached, retry later") from exc
    except anthropic.APIStatusError as exc:
        log.error("Claude API error %s (request id %s)", exc.status_code, exc.request_id)
        raise HTTPException(status_code=502, detail="Upstream model error") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(status_code=503, detail="Could not reach the Claude API") from exc

    r = out.result
    return QueryResponse(
        answer=r.answer,
        answerable=r.answerable,
        verified=r.verified,
        unsupported_claims=sum(c.status == "unsupported" for c in r.claims),
        claims=[
            ClaimOut(
                claim=c.claim,
                status=c.status,
                overlap=c.overlap,
                citations=[CitationOut(**cc.__dict__) for cc in c.citations],
            )
            for c in r.claims
        ],
        sources=_sources(out.sources),
        model=r.model,
        trace=_trace(out.trace) if req.debug else None,
    )

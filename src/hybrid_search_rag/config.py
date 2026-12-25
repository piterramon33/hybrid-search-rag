"""Runtime configuration, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """A required setting (usually an API key) is missing."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- API keys (Anthropic also resolves `ant auth login` profiles on its own) ---
    # Read from .env too. The Anthropic SDK only sees real environment variables, so this
    # is passed to the client explicitly; when unset the SDK resolves its own credentials.
    anthropic_api_key: str | None = None
    cohere_api_key: str | None = None
    pinecone_api_key: str | None = None

    # --- Corpus and local chunk store (source of truth for BM25 and chunk lookups) ---
    docs_dir: Path = Path("data/docs")
    chunk_store_path: Path = Path("data/chunks.jsonl")
    chunk_size: int = 900
    chunk_overlap: int = 150

    # --- Step 1: embeddings + Pinecone ---
    embed_model: str = "embed-v4.0"
    embed_dimension: int = 1536  # must match the embedding model's output size
    pinecone_index: str = "internal-docs"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- Steps 2-4: retrieval, fusion, rerank ---
    dense_k: int = 25
    sparse_k: int = 25
    rrf_k: int = 60
    # Each list's RRF vote is weight / (rrf_k + rank). Only the ratio matters; equal weights
    # are the textbook default. Compare settings with `hybrid-rag fusion-sweep`.
    rrf_dense_weight: float = Field(default=1.0, ge=0.0)
    rrf_sparse_weight: float = Field(default=1.0, ge=0.0)
    rerank_candidates: int = 30
    rerank_model: str = "rerank-v4.0-pro"
    top_k: int = 6
    min_rerank_score: float = 0.0

    # --- Step 5: generation + verification ---
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"  # low | medium | high | xhigh | max
    claude_max_tokens: int = 16000
    # Server-side refusal fallback. "default" lets the API pick; empty string disables it.
    claude_fallbacks: str = "default"
    min_support_overlap: float = 0.3  # share of a claim's content words found in its cited text
    drop_unsupported_claims: bool = False

    # --- Service ---
    rag_api_key: str | None = None  # when set, /ingest, /search and /query need X-API-Key
    # Without RAG_API_KEY the service refuses to start unless this is true. `hybrid-rag serve`
    # sets it for you on a loopback address; never set it on a server others can reach.
    allow_unauthenticated: bool = False
    # Requests to /ingest, /search and /query, shared by all callers of one process; 0 = no
    # limit. A trial Cohere key allows about 1,000 calls a month per endpoint, so with one set
    # RATE_LIMIT_PER_DAY to about 30.
    rate_limit_per_minute: int = Field(default=30, ge=0)
    rate_limit_per_day: int = Field(default=0, ge=0)

    @field_validator("anthropic_api_key", "cohere_api_key", "pinecone_api_key", "rag_api_key", mode="before")
    @classmethod
    def _clean_key(cls, value):
        # A key piped from Windows PowerShell can start with a byte order mark, which no HTTP
        # header can carry, and a pasted one can have spaces around it. A blank key is unset:
        # `RAG_API_KEY=` in .env must not count as a key, or as an empty-string password.
        return (value.replace("\ufeff", "").strip() or None) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _one_retriever_counts(self) -> "Settings":
        if self.rrf_dense_weight == 0 and self.rrf_sparse_weight == 0:
            raise ValueError("RRF_DENSE_WEIGHT and RRF_SPARSE_WEIGHT cannot both be 0")
        return self


NO_API_KEY = (
    "RAG_API_KEY is not set, so /ingest, /search and /query would be open to anyone who can reach "
    "the service. Set RAG_API_KEY (clients then send it as X-API-Key), or set "
    "ALLOW_UNAUTHENTICATED=true to serve without a key on a machine only you can reach."
)


def auth_unconfigured(settings: Settings) -> bool:
    """True when the service would run with no API key and no explicit opt-out."""
    return not settings.rag_api_key and not settings.allow_unauthenticated


@lru_cache
def get_settings() -> Settings:
    return Settings()

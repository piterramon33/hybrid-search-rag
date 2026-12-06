"""Step 04: rerank the fused candidates with Cohere and keep the top k."""

import cohere

from .config import ConfigError
from .models import ScoredChunk


def format_for_rerank(item: ScoredChunk) -> str:
    c = item.chunk
    # Cohere recommends YAML-like text for structured documents.
    return f"title: {c.title}\nsection: {c.section}\nsource: {c.source}\ntext: {c.text}"


class CohereReranker:
    def __init__(self, api_key: str | None, model: str):
        if not api_key:
            raise ConfigError("COHERE_API_KEY must be set for reranking")
        self.client = cohere.ClientV2(api_key=api_key)
        self.model = model

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int, min_score: float = 0.0
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=[format_for_rerank(c) for c in candidates],
            top_n=min(top_k, len(candidates)),
        )
        kept: list[ScoredChunk] = []
        for result in response.results:  # already sorted by relevance_score, best first
            if result.relevance_score < min_score:
                continue
            kept.append(
                ScoredChunk(
                    chunk=candidates[result.index].chunk,
                    score=float(result.relevance_score),
                    rank=len(kept) + 1,
                )
            )
        return kept

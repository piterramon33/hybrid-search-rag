"""Step 02: BM25 keyword index over the same chunk set (rank_bm25)."""

import re

from rank_bm25 import BM25Okapi

from .models import Chunk, ScoredChunk

_TOKEN = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or that the this to "
    "was were what when where which who why will with do does can should our we you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """Rebuilt from the chunk store at startup and after every ingest (cheap at internal-docs scale)."""

    def __init__(self, chunks: list[Chunk]):
        self.build(chunks)

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        # Title and section are indexed too, so "rollback runbook" matches the heading.
        corpus = [tokenize(f"{c.title} {c.section} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[ScoredChunk] = []
        for i in order[:k]:
            if scores[i] <= 0:
                break
            results.append(ScoredChunk(chunk=self.chunks[i], score=float(scores[i]), rank=len(results) + 1))
        return results

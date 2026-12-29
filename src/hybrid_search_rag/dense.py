"""Step 01 (part 2): embed chunks with Cohere and store/query them in Pinecone via LangChain."""

import time

from langchain_cohere import CohereEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from .config import ConfigError, Settings
from .models import Chunk, ScoredChunk
from .store import ChunkStore


class PineconeRetriever:
    def __init__(self, settings: Settings, store: ChunkStore):
        if not settings.pinecone_api_key or not settings.cohere_api_key:
            raise ConfigError("PINECONE_API_KEY and COHERE_API_KEY must be set for dense retrieval")
        self.settings = settings
        self.store = store
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.embeddings = CohereEmbeddings(model=settings.embed_model, cohere_api_key=settings.cohere_api_key)
        self._vectorstore: PineconeVectorStore | None = None

    def ensure_index(self) -> None:
        name = self.settings.pinecone_index
        if not self.pc.has_index(name):
            self.pc.create_index(
                name=name,
                dimension=self.settings.embed_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.settings.pinecone_cloud, region=self.settings.pinecone_region),
            )
            while not self.pc.describe_index(name).status.ready:
                time.sleep(1)
        else:
            dim = self.pc.describe_index(name).dimension
            if dim != self.settings.embed_dimension:
                raise RuntimeError(
                    f"Index '{name}' has dimension {dim}, but EMBED_DIMENSION is "
                    f"{self.settings.embed_dimension}. Use another index or match the embedding model."
                )

    @property
    def vectorstore(self) -> PineconeVectorStore:
        if self._vectorstore is None:
            self._vectorstore = PineconeVectorStore(
                index=self.pc.Index(self.settings.pinecone_index),
                embedding=self.embeddings,
                namespace=self.settings.pinecone_namespace,
            )
        return self._vectorstore

    def upsert(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.vectorstore.add_texts(
            texts=[c.embed_text for c in chunks],
            metadatas=[
                {"chunk_id": c.id, "source": c.source, "title": c.title, "section": c.section} for c in chunks
            ],
            ids=[c.id for c in chunks],
        )

    def list_ids(self) -> set[str]:
        """Every vector id in the namespace (Pinecone lists them 100 at a time); embeds nothing."""
        index = self.pc.Index(self.settings.pinecone_index)
        ids: set[str] = set()
        for page in index.list(namespace=self.settings.pinecone_namespace):
            ids.update(page)
        return ids

    def delete(self, ids: list[str]) -> None:
        for i in range(0, len(ids), 1000):
            self.vectorstore.delete(ids=ids[i : i + 1000])

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        scored: list[ScoredChunk] = []
        for doc, score in results:
            chunk = self.store.get(doc.metadata.get("chunk_id", doc.id or ""))
            if chunk is None:  # vector left over from an older ingest; skip it
                continue
            scored.append(ScoredChunk(chunk=chunk, score=float(score), rank=len(scored) + 1))
        return scored

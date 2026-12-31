"""Plain data types shared by every pipeline stage."""

from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Chunk:
    """One piece of a source document. `id` is deterministic, so Pinecone and BM25 agree on it."""

    id: str
    source: str
    title: str
    section: str
    start_index: int
    text: str

    @property
    def embed_text(self) -> str:
        """What the dense index embeds."""
        return embed_text(self.title, self.section, self.text)

    def to_dict(self) -> dict:
        return asdict(self)


def embed_text(title: str, section: str, text: str) -> str:
    """The chunk under its headings: "holds 81 questions" alone does not say which document it is from."""
    return f"{title}\n{section}\n{text}"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int = 0  # 1-based position in the list it came from


@dataclass
class Citation:
    """A span of a source document that Claude cited (Anthropic citations API, char_location)."""

    document_index: int  # position of the document in the request = position in the reranked list
    cited_text: str
    start_char_index: int
    end_char_index: int


@dataclass
class AnswerBlock:
    """A text block from Claude's answer and the citations attached to it."""

    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class RawAnswer:
    blocks: list[AnswerBlock]
    model: str
    stop_reason: str | None


ClaimStatus = Literal["supported", "weak", "unsupported"]


@dataclass
class CitationCheck:
    source_number: int  # 1-based, matches the [n] marker in the answer
    chunk_id: str | None
    cited_text: str
    valid: bool
    reason: str


@dataclass
class ClaimCheck:
    claim: str
    status: ClaimStatus
    overlap: float
    citations: list[CitationCheck]


@dataclass
class VerifiedAnswer:
    answer: str
    claims: list[ClaimCheck]
    verified: bool  # True when every claim is supported or weak, none unsupported
    answerable: bool
    model: str
    stop_reason: str | None
    gap: bool = False  # the answer says which part of the question the docs do not cover

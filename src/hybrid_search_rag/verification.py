"""Step 05 (part 2): check that every claim in the answer maps to a source.

A claim is a text block of Claude's answer. For each one:
  1. Each citation must point at a document that was sent (the reranked top k).
  2. Its `cited_text` must appear in that chunk's text (whitespace-normalized).
  3. The claim's content words must overlap the cited text enough (lexical support score).

Status: "supported" (valid citation, overlap >= threshold), "weak" (valid citation, low
overlap, probably paraphrased), "unsupported" (substantive text with no valid citation).
"""

import re

from .generation import NOT_FOUND
from .models import (
    AnswerBlock,
    CitationCheck,
    ClaimCheck,
    RawAnswer,
    ScoredChunk,
    VerifiedAnswer,
)
from .sparse import tokenize

_WS = re.compile(r"\s+")
MIN_CLAIM_WORDS = 5


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def _stems(text: str) -> set[str]:
    # Crude prefix stemming: "deploys", "deployed" and "deployment" share "deploy".
    return {t[:6] for t in tokenize(text)}


def is_substantive(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped.endswith(":") or stripped == NOT_FOUND:
        return False
    return len(re.findall(r"\w+", stripped)) >= MIN_CLAIM_WORDS


def support_overlap(claim: str, cited_texts: list[str]) -> float:
    claim_stems = _stems(claim)
    if not claim_stems:
        return 1.0
    source_stems = set().union(*(_stems(t) for t in cited_texts)) if cited_texts else set()
    return len(claim_stems & source_stems) / len(claim_stems)


def check_citation(citation, chunks: list[ScoredChunk]) -> CitationCheck:
    number = citation.document_index + 1
    if not 0 <= citation.document_index < len(chunks):
        return CitationCheck(
            number, None, citation.cited_text, False, "cites a document that was not provided"
        )
    chunk = chunks[citation.document_index].chunk
    cited = _norm(citation.cited_text)
    if not cited:
        return CitationCheck(number, chunk.id, citation.cited_text, False, "empty cited text")
    if cited not in _norm(chunk.text):
        return CitationCheck(number, chunk.id, citation.cited_text, False, "cited text not found in source")
    exact = chunk.text[citation.start_char_index : citation.end_char_index]
    reason = "exact span match" if _norm(exact) == cited else "text found in source (offsets differ)"
    return CitationCheck(number, chunk.id, citation.cited_text, True, reason)


def check_block(block: AnswerBlock, chunks: list[ScoredChunk], min_overlap: float) -> ClaimCheck:
    checks = [check_citation(c, chunks) for c in block.citations]
    valid = [c for c in checks if c.valid]
    overlap = support_overlap(block.text, [c.cited_text for c in valid])
    if not valid:
        status = "unsupported"
    elif overlap >= min_overlap:
        status = "supported"
    else:
        status = "weak"
    return ClaimCheck(claim=block.text.strip(), status=status, overlap=round(overlap, 3), citations=checks)


def verify_answer(
    raw: RawAnswer,
    chunks: list[ScoredChunk],
    min_overlap: float = 0.3,
    drop_unsupported: bool = False,
) -> VerifiedAnswer:
    full_text = "".join(b.text for b in raw.blocks).strip()
    answerable = bool(full_text) and not full_text.startswith(NOT_FOUND)

    claims: list[ClaimCheck] = []
    parts: list[str] = []
    for block in raw.blocks:
        if not block.citations and not is_substantive(block.text):
            parts.append(block.text)  # framing text, whitespace, bullets: kept, not a claim
            continue
        check = check_block(block, chunks, min_overlap)
        claims.append(check)
        if check.status == "unsupported" and drop_unsupported:
            continue
        markers = sorted({c.source_number for c in check.citations if c.valid})
        parts.append(block.text + "".join(f"[{n}]" for n in markers))

    if not answerable:
        claims = []
    verified = all(c.status != "unsupported" for c in claims)
    return VerifiedAnswer(
        answer="".join(parts).strip() if answerable else NOT_FOUND,
        claims=claims,
        verified=verified,
        answerable=answerable,
        model=raw.model,
        stop_reason=raw.stop_reason,
    )

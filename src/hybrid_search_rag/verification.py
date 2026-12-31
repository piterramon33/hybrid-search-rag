"""Step 05 (part 2): check that every claim in the answer maps to a source.

Claude's citations API splits the answer into text blocks at citation boundaries. A cited
block is one claim. An uncited block can hold framing text ("Here is what I found:"),
list markers and real statements all at once, so it is split into lines and sentences and
each substantive piece becomes its own claim. Markdown headings are not claims. An uncited
sentence opening that runs straight into a cited block ("When you type `/incident declare`,"
followed by the cited "the bot creates a channel ...") is joined to that block and checked as
one claim, so its words still count in the overlap score. The same goes for the end of a
sentence that a cited block leaves open: the cited "10 minutes to ack" followed by the uncited
" before it goes further up." is one claim. For each claim:
  1. Each citation must point at a document that was sent (the reranked top k).
  2. Its `cited_text` must appear in that chunk's text (whitespace-normalized).
  3. The claim's content words must overlap the cited text (lexical support score).

Status: "supported" (valid citation, overlap >= threshold), "weak" (valid citation, low
overlap: usually a paraphrase, worth a human look), "unsupported" (substantive text with
no valid citation). Gap notes that start with GAP_TAG are not claims.
"""

import re

from .generation import GAP_TAG, NOT_FOUND, NOT_FOUND_TAG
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
_TAGS = re.compile(rf"(?:{re.escape(GAP_TAG)}|{re.escape(NOT_FOUND_TAG)})[ \t]*")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def _stems(text: str) -> set[str]:
    # Crude prefix stemming: "deploys", "deployed" and "deployment" share "deploy".
    return {t[:6] for t in tokenize(text)}


_MARKUP = re.compile(r"^(?:[-*•>]+|\d+[.)]|#+)\s*|[*_`]+")
# Keep the separators so the pieces join back into the exact original text.
_LINE_SPLIT = re.compile(r"(\n+)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])(\s+)")
# Sentence-ending punctuation, allowing closing quotes, brackets and markdown after it.
_SENTENCE_END = re.compile(r"[.!?][\"')\]*_`]*$")
# "# Title" or a line wrapped whole in bold: "**Title**" / "__Title__".
_HEADING = re.compile(r"^(?:#{1,6}\s+\S.*|(\*\*|__)(?:(?!\1).)+\1)$")


def _strip_markup(text: str) -> str:
    return _MARKUP.sub("", text.strip()).strip()


def ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search(text.strip()))


def is_heading(line: str) -> bool:
    """A markdown heading: `# Title` or a wholly bold line, without sentence-ending punctuation.

    "**Saturday deploys are fine.**" is a bold sentence, not a heading, so it stays a claim.
    """
    text = line.strip()
    return bool(_HEADING.match(text)) and not ends_sentence(text)


def _is_whole_line(full: str, start: int, segment: str) -> bool:
    """True when `segment`, found at `full[start:]`, is a line of its own in the answer."""
    rest = full[start + len(segment) :].lstrip(" \t")
    return (start == 0 or full[start - 1] == "\n") and (not rest or rest.startswith("\n"))


def lead_in_index(segments: list[str], next_block: AnswerBlock | None) -> int | None:
    """Index of a sentence opening that the next, cited block completes, if there is one.

    The citations API splits at citation boundaries, so "When you type `/incident declare`,"
    can arrive uncited with the cited "the bot creates a channel ..." as the next block. Such
    an opening is the last piece of the uncited block, does not end a sentence, and continues
    on the same line straight into a cited block.
    """
    if next_block is None or not next_block.citations:
        return None
    if next_block.text.lstrip(" \t").startswith("\n"):
        return None
    for i in range(len(segments) - 1, -1, -1):
        piece = segments[i]
        if not piece.strip():
            if "\n" in piece:
                return None
            continue
        if is_substantive(piece) and not ends_sentence(piece) and not is_heading(piece):
            return i
        return None
    return None


def sentence_tail(block: AnswerBlock, next_block: AnswerBlock | None) -> str:
    """The uncited end of a sentence that a cited block leaves open, or "" if there is none.

    "10 minutes to ack" can arrive cited with " before it goes further up." as the next,
    uncited block. Such an ending is the first piece of the uncited block, sits on the same
    line, and follows a cited block that does not end a sentence. Only a substantive ending
    is taken: a short one is not a claim of its own anyway.
    """
    if not block.citations or next_block is None or next_block.citations:
        return ""
    if ends_sentence(block.text) or block.text.rstrip(" \t").endswith("\n"):
        return ""
    if next_block.text.lstrip(" \t").startswith("\n"):
        return ""
    segments = split_segments(next_block.text)
    first = segments[0] if segments else ""
    return first if is_substantive(first) else ""


def is_substantive(text: str) -> bool:
    """True for a statement that needs a source; False for framing, markers and gap notes."""
    stripped = _strip_markup(text)
    if not stripped or stripped.endswith(":"):
        return False
    if stripped.startswith((NOT_FOUND, NOT_FOUND_TAG, GAP_TAG)):
        return False
    return len(re.findall(r"\w+", stripped)) >= MIN_CLAIM_WORDS


def split_segments(text: str) -> list[str]:
    """Split uncited text into lines and sentences; "".join(result) == text."""
    pieces: list[str] = []
    for line in _LINE_SPLIT.split(text):
        if not line or line.startswith("\n"):
            pieces.append(line)
        else:
            pieces.extend(_SENTENCE_SPLIT.split(line))
    return [p for p in pieces if p]


def not_found_reply(text: str) -> str | None:
    """The not-found sentence in `text`, without its tag, or None when `text` is an answer.

    Only the first sentence is kept: anything after it is unchecked, so it is not shown.
    """
    stripped = text.strip().lstrip("*_ ")
    if stripped.startswith(NOT_FOUND):
        return NOT_FOUND
    if not stripped.startswith(NOT_FOUND_TAG):
        return None
    segments = split_segments(stripped.removeprefix(NOT_FOUND_TAG).strip())
    return segments[0].strip() if segments else NOT_FOUND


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
    not_found = not_found_reply(full_text) if full_text else NOT_FOUND
    answerable = not_found is None

    full = "".join(b.text for b in raw.blocks)
    claims: list[ClaimCheck] = []
    parts: list[str] = []
    lead = ""  # an uncited sentence opening, checked together with the cited block it leads into
    taken = ""  # the start of this uncited block, already checked as the previous claim's ending
    offset = 0
    for i, block in enumerate(raw.blocks):
        start, offset = offset, offset + len(block.text)
        next_block = raw.blocks[i + 1] if i + 1 < len(raw.blocks) else None
        if not block.citations:
            # Uncited text: framing, headings and gap notes are kept as is; each substantive
            # sentence is an unsupported claim (and is removed when drop_unsupported).
            segments = split_segments(block.text[len(taken) :])
            lead_at = lead_in_index(segments, next_block)
            pos = start + len(taken)
            taken = ""
            for j, segment in enumerate(segments):
                seg_start, pos = pos, pos + len(segment)
                if j == lead_at:
                    lead = segment
                    continue
                heading = is_heading(segment) and _is_whole_line(full, seg_start, segment)
                if is_substantive(segment) and not heading:
                    claims.append(
                        ClaimCheck(claim=segment.strip(), status="unsupported", overlap=0.0, citations=[])
                    )
                    if drop_unsupported:
                        continue
                parts.append(segment)
            continue

        # A lead-in and a sentence ending become part of this claim, so the word-overlap check
        # covers them too: wording that says more than the source lowers the overlap and shows
        # up as "weak". The markers go after the whole sentence.
        taken = sentence_tail(block, next_block)
        text = block.text + taken
        check = check_block(AnswerBlock(lead + text, block.citations), chunks, min_overlap)
        claims.append(check)
        if check.status == "unsupported" and drop_unsupported:
            lead = ""
            continue
        markers = "".join(f"[{n}]" for n in sorted({c.source_number for c in check.citations if c.valid}))
        body = text.rstrip()
        parts.append(lead + body + markers + text[len(body) :])
        lead = ""

    if not answerable:
        claims = []
    verified = all(c.status != "unsupported" for c in claims)
    answer = "".join(parts).strip()
    return VerifiedAnswer(
        answer=_TAGS.sub("", answer) if not_found is None else not_found,
        claims=claims,
        verified=verified,
        answerable=answerable,
        model=raw.model,
        stop_reason=raw.stop_reason,
        gap=answerable and bool(_TAGS.search(answer)),
    )

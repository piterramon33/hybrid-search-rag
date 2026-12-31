"""Step 05 (part 1): answer with Claude, using the native citations API.

Each reranked chunk is sent as a plain-text `document` block with citations enabled. Claude's
reply comes back as text blocks; cited blocks carry `char_location` citations whose
`cited_text` is an exact span of the source document. verification.py then checks every claim.
"""

import anthropic

from .config import Settings
from .models import AnswerBlock, Citation, RawAnswer, ScoredChunk

# The reply when retrieval returned nothing, so Claude is not called.
NOT_FOUND = "I couldn't find this in the internal docs."
# Claude writes these two replies in the language of the question, behind a tag that is always the
# same. The verifier goes by the tag and removes it from the answer.
NOT_FOUND_TAG = "[[NOT-FOUND]]"
GAP_TAG = "[[GAP]]"

SYSTEM_PROMPT = f"""You answer questions for employees using only the internal documents provided.

- Do not use outside knowledge.
- Write the whole answer in the language of the question, also when the documents are in
  another language: translate what they say instead of copying their sentences. Keep
  commands, code, file names, setting names, values and product names exactly as written.
- Put table rows and diagrams into sentences; do not paste them.
- Cite every sentence that says something about the subject. An automated checker flags
  each uncited sentence as unsupported. A sentence you translate or reword needs its
  citation just as much as a quoted one, the first sentence of the answer above all.
- Open with the fact that answers the question, as a cited sentence. Never give the
  answer as a sentence of its own ahead of the passage that shows it. Join them into one
  cited sentence instead:
  - Not an uncited "No, vendors cannot sign contracts directly." followed by a cited
    "Contracts are signed by legal."
  - But one cited sentence: "No: contracts are signed by legal, not by the vendor's team."
- A conclusion that combines several passages, such as "So a new vendor contract needs
  sign-off from both legal and procurement.", must cite every passage it rests on.
- Do not restate something already said ("In other words, ...", "That means ...", a
  bold summary line). Say it once, cited. Do not open the answer or a bullet with an
  uncited sentence that sums up what follows, in bold or not.
- Uncited text is allowed only for a short heading, a lead-in ending in ":", the
  {NOT_FOUND_TAG} reply and the {GAP_TAG} line described below. Those two take no citation.
- If the documents do not contain the answer, reply only with {NOT_FOUND_TAG} followed by
  one sentence saying so in the language of the question. In English:
  "{NOT_FOUND_TAG} {NOT_FOUND}"
- If the documents only partly answer the question, answer that part, then end with one
  line that starts with {GAP_TAG} and names what is missing, all of it in the language of
  the question. Put no facts on that line. For a question in English:
  "{GAP_TAG} Not covered in the docs: ..."; in Spanish:
  "{GAP_TAG} No cubierto en los documentos: ..."
- Write both tags exactly as shown, never translated.
- Anything about what the documents do not say (for example "the docs don't say how
  often vendors are re-checked" or "no extra approval is mentioned") goes only on that
  final line.
  Never open the answer with it: start with what the documents do say, cited.
- Be concise and direct. Use short paragraphs or bullet lists."""

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_documents(chunks: list[ScoredChunk]) -> list[dict]:
    docs = []
    for item in chunks:
        c = item.chunk
        label = f"{c.title} > {c.section}" if c.section and c.section != c.title else c.title
        docs.append(
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": c.text},
                "title": f"{label} ({c.source})",
                "citations": {"enabled": True},
            }
        )
    return docs


def to_raw_answer(response) -> RawAnswer:
    """Keep only text blocks (skips thinking and fallback blocks) in a provider-neutral shape."""
    blocks: list[AnswerBlock] = []
    for block in response.content:
        if block.type != "text":
            continue
        citations = [
            Citation(
                document_index=c.document_index,
                cited_text=c.cited_text,
                start_char_index=c.start_char_index,
                end_char_index=c.end_char_index,
            )
            for c in (block.citations or [])
            if c.type == "char_location"
        ]
        blocks.append(AnswerBlock(text=block.text, citations=citations))
    return RawAnswer(blocks=blocks, model=response.model, stop_reason=response.stop_reason)


class GenerationRefused(RuntimeError):
    pass


class ClaudeGenerator:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        if client is None:
            key = settings.anthropic_api_key
            client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.client = client

    def generate(self, question: str, chunks: list[ScoredChunk]) -> RawAnswer:
        if not chunks:
            return RawAnswer(
                blocks=[AnswerBlock(text=NOT_FOUND)],
                model=self.settings.claude_model,
                stop_reason="no_context",
            )

        kwargs: dict = {}
        if self.settings.claude_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = self.settings.claude_fallbacks
        response = self.client.beta.messages.create(
            model=self.settings.claude_model,
            max_tokens=self.settings.claude_max_tokens,
            output_config={"effort": self.settings.claude_effort},
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [*build_documents(chunks), {"type": "text", "text": question}],
                }
            ],
            **kwargs,
        )
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise GenerationRefused(f"Claude declined to answer (category: {category})")
        return to_raw_answer(response)

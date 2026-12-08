from anthropic.types.beta import BetaMessage

from hybrid_search_rag.config import Settings
from hybrid_search_rag.generation import (
    FALLBACK_BETA,
    GAP_PREFIX,
    NOT_FOUND,
    ClaudeGenerator,
    to_raw_answer,
)
from hybrid_search_rag.models import AnswerBlock, Chunk, Citation, RawAnswer, ScoredChunk
from hybrid_search_rag.verification import split_segments, verify_answer

SOURCE = (
    "Production deploys are allowed Monday to Thursday between 09:00 and 16:00 UTC. "
    "Friday deploys need written approval from the on-call engineering manager."
)
CHUNKS = [ScoredChunk(Chunk("c1", "deploy.md", "Deploy", "Windows", 0, SOURCE), 0.9, 1)]
SPAN = "Production deploys are allowed Monday to Thursday between 09:00 and 16:00 UTC."


def cite(text=SPAN, doc=0, start=0, end=None):
    return Citation(
        document_index=doc,
        cited_text=text,
        start_char_index=start,
        end_char_index=len(SPAN) if end is None else end,
    )


def raw(*blocks):
    return RawAnswer(blocks=list(blocks), model="m", stop_reason="end_turn")


def test_supported_claim_gets_inline_marker():
    result = verify_answer(
        raw(AnswerBlock("You can deploy to production Monday to Thursday, 09:00-16:00 UTC.", [cite()])),
        CHUNKS,
    )
    assert result.verified and result.answerable
    assert result.claims[0].status == "supported"
    assert result.claims[0].citations[0].reason == "exact span match"
    assert result.answer.endswith("UTC.[1]")


def test_uncited_substantive_claim_is_unsupported():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys are allowed Monday to Thursday.", [cite()]),
            AnswerBlock(" Saturday deploys are always fine for everyone."),
        ),
        CHUNKS,
    )
    assert not result.verified
    assert [c.status for c in result.claims] == ["supported", "unsupported"]


def test_framing_text_is_not_a_claim():
    # The citations API only splits at citation boundaries, so framing text and list
    # markers between citations arrive merged into one uncited block.
    result = verify_answer(
        raw(
            AnswerBlock("Here is what the deploy docs say about this:\n\n- "),
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock("\n- **Friday**: "),
            AnswerBlock("Friday deploys need written approval from the on-call manager.", [cite()]),
            AnswerBlock("\n"),
        ),
        CHUNKS,
    )
    assert len(result.claims) == 2 and result.verified
    assert result.answer.startswith("Here is what the deploy docs say about this:\n\n- Deploys run")
    assert "Thursday.[1]\n- **Friday**: Friday" in result.answer


def test_uncited_sentence_inside_merged_block_is_caught():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(" Also, staging is wiped every Sunday night at midnight.\n\n- "),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert [c.status for c in result.claims] == ["supported", "unsupported"]
    assert result.claims[1].claim == "Also, staging is wiped every Sunday night at midnight."
    assert "staging" not in result.answer and not result.verified


def test_gap_note_is_not_a_claim():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(f"\n\n{GAP_PREFIX} whether deploys are allowed on public holidays."),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert result.verified and len(result.claims) == 1
    assert result.answer.endswith("public holidays.")


def test_split_segments_roundtrip():
    text = "Intro line:\n\n- First fact here. Second fact here!\n- Third"
    assert "".join(split_segments(text)) == text


def test_citation_to_unknown_document_is_invalid():
    result = verify_answer(
        raw(AnswerBlock("Deploys run Monday to Thursday every week.", [cite(doc=5)])), CHUNKS
    )
    assert result.claims[0].status == "unsupported"
    assert result.claims[0].citations[0].reason == "cites a document that was not provided"


def test_fabricated_cited_text_is_invalid():
    result = verify_answer(
        raw(
            AnswerBlock(
                "Deploys run on weekends too, every weekend.", [cite(text="Deploys run on weekends.")]
            )
        ),
        CHUNKS,
    )
    assert result.claims[0].status == "unsupported"
    assert result.claims[0].citations[0].reason == "cited text not found in source"


def test_low_overlap_is_weak_not_unsupported():
    result = verify_answer(
        raw(AnswerBlock("Releasing on Fridays requires a manager's sign-off in writing.", [cite()])), CHUNKS
    )
    assert result.claims[0].status == "weak"
    assert result.verified  # weak claims are flagged but do not fail verification


def test_drop_unsupported_removes_claim_from_answer():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(" Saturday deploys are always fine for everyone."),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert "Saturday" not in result.answer


def test_not_found_answer():
    result = verify_answer(raw(AnswerBlock(NOT_FOUND)), CHUNKS)
    assert not result.answerable and result.verified and result.claims == []


# ---- Claude request/response shape (no network) -----------------------------
def make_message() -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "Per the deploy doc, ", "citations": None},
                {
                    "type": "text",
                    "text": "production deploys run Monday to Thursday, 09:00 to 16:00 UTC.",
                    "citations": [
                        {
                            "type": "char_location",
                            "cited_text": SPAN,
                            "document_index": 0,
                            "document_title": "Deploy",
                            "start_char_index": 0,
                            "end_char_index": len(SPAN),
                            "file_id": None,
                        }
                    ],
                },
            ],
        }
    )


class FakeMessages:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return make_message()


class FakeClient:
    def __init__(self):
        self.beta = type("Beta", (), {})()
        self.beta.messages = FakeMessages()


def test_to_raw_answer_skips_thinking_and_keeps_citations():
    answer = to_raw_answer(make_message())
    assert [b.text for b in answer.blocks][0] == "Per the deploy doc, "
    assert answer.blocks[1].citations[0].cited_text == SPAN


def test_claude_generator_sends_cited_documents():
    client = FakeClient()
    gen = ClaudeGenerator(Settings(_env_file=None), client=client)
    answer = gen.generate("When can I deploy?", CHUNKS)
    kwargs = client.beta.messages.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["betas"] == [FALLBACK_BETA] and kwargs["fallbacks"] == "default"
    doc = kwargs["messages"][0]["content"][0]
    assert doc["type"] == "document" and doc["citations"] == {"enabled": True}
    assert doc["source"]["data"] == SOURCE
    assert kwargs["messages"][0]["content"][-1] == {"type": "text", "text": "When can I deploy?"}
    assert verify_answer(answer, CHUNKS).verified


def test_api_key_from_settings_reaches_the_client(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=test-key-from-dotenv\n", encoding="utf-8")
    gen = ClaudeGenerator(Settings(_env_file=env))
    assert gen.client.api_key == "test-key-from-dotenv"

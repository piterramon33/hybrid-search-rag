from anthropic.types.beta import BetaMessage

from hybrid_search_rag.config import Settings
from hybrid_search_rag.generation import (
    FALLBACK_BETA,
    GAP_TAG,
    NOT_FOUND,
    NOT_FOUND_TAG,
    SYSTEM_PROMPT,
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
            AnswerBlock(
                f"\n\n{GAP_TAG} Not covered in the docs: whether deploys are allowed on public holidays."
            ),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert result.verified and result.gap and len(result.claims) == 1
    assert result.answer.endswith(
        "\n\nNot covered in the docs: whether deploys are allowed on public holidays."
    )


def test_gap_note_in_another_language():
    note = "No cubierto en los documentos: si se puede desplegar en días festivos."
    cited = AnswerBlock("Se despliega de lunes a jueves.", [cite()])
    result = verify_answer(raw(cited, AnswerBlock(f"\n\n{GAP_TAG} {note}")), CHUNKS)
    assert result.verified and result.gap and result.answer.endswith(f"\n\n{note}")
    untagged = verify_answer(raw(cited, AnswerBlock(f"\n\n{note}")), CHUNKS)
    assert not untagged.verified and not untagged.gap  # only the tag exempts a line


def test_facts_after_a_gap_note_are_still_checked():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(
                f"\n\n{GAP_TAG} Not covered in the docs: holidays. Staging is wiped every Sunday night."
            ),
        ),
        CHUNKS,
    )
    assert [c.claim for c in result.claims if c.status == "unsupported"] == [
        "Staging is wiped every Sunday night."
    ]


# ---- Shapes seen in the live eval (k-incident-cmd, p-db-write, m-rollback-pm, ...) ----
FRIDAY = "Friday deploys need written approval from the on-call engineering manager."
FRIDAY_AT = SOURCE.index(FRIDAY)


def cite_friday():
    return cite(text=FRIDAY, start=FRIDAY_AT, end=FRIDAY_AT + len(FRIDAY))


def test_lead_in_completed_by_cited_text_is_part_of_the_claim():
    # k-incident-cmd: "When you type `/incident declare`," + cited "the bot creates ..."
    lead = "When you want to ship to `production`, "
    result = verify_answer(
        raw(
            AnswerBlock(lead),
            AnswerBlock("deploys are allowed Monday to Thursday between 09:00 and 16:00 UTC.", [cite()]),
        ),
        CHUNKS,
    )
    assert result.verified and len(result.claims) == 1
    assert result.claims[0].claim.startswith("When you want to ship")
    assert result.answer == lead + "deploys are allowed Monday to Thursday between 09:00 and 16:00 UTC.[1]"


def test_lead_in_after_bold_label_in_a_list():
    # p-db-write: "- **How long it lasts:** the access" + cited "expires after 8 hours."
    result = verify_answer(
        raw(
            AnswerBlock("Here is how it works:\n\n- **When you can ship:** the production deploys are "),
            AnswerBlock("allowed Monday to Thursday between 09:00 and 16:00 UTC.", [cite()]),
            AnswerBlock("\n"),
        ),
        CHUNKS,
    )
    assert result.verified and [c.status for c in result.claims] == ["supported"]
    assert "- **When you can ship:** the production deploys are allowed" in result.answer


def test_markdown_headings_are_not_claims():
    # m-rollback-pm: "**What to file after a rollback**" on a line of its own
    result = verify_answer(
        raw(
            AnswerBlock("**What you need to know about deploy windows**\n\n- "),
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock("\n\n### When Friday deploys need extra approval\n\n- "),
            AnswerBlock("Friday deploys need written approval from the on-call manager.", [cite_friday()]),
        ),
        CHUNKS,
    )
    assert result.verified and len(result.claims) == 2


def test_bold_sentence_is_still_a_claim():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock("\n\n**Saturday deploys are always fine for everyone.**\n"),
        ),
        CHUNKS,
    )
    assert not result.verified
    assert result.claims[1].claim == "**Saturday deploys are always fine for everyone.**"


def test_uncited_full_sentence_before_cited_text_stays_unsupported():
    # p-conference: an uncited summary sentence, then cited bullets
    result = verify_answer(
        raw(
            AnswerBlock("For a Friday deploy you need sign-off from your manager and the CTO.\n\n- "),
            AnswerBlock("Friday deploys need written approval from the on-call manager.", [cite_friday()]),
        ),
        CHUNKS,
    )
    assert not result.verified
    assert result.claims[0].status == "unsupported" and "CTO" in result.claims[0].claim


def test_bare_yes_no_sentence_is_unsupported_but_the_joined_form_verifies():
    # The two shapes SYSTEM_PROMPT contrasts: a standalone answer ahead of the cited fact
    # is flagged, the same answer joined into the cited sentence is not.
    bare = verify_answer(
        raw(
            AnswerBlock("No, you cannot deploy on Friday without sign-off. "),
            AnswerBlock("Friday deploys need written approval from the on-call manager.", [cite_friday()]),
        ),
        CHUNKS,
    )
    assert [c.status for c in bare.claims] == ["unsupported", "supported"]
    joined_text = "No: Friday deploys need written approval from the on-call manager."
    joined = verify_answer(raw(AnswerBlock(joined_text, [cite_friday()])), CHUNKS)
    assert joined.verified and [c.status for c in joined.claims] == ["supported"]
    assert "Join them into one" in SYSTEM_PROMPT


def test_uncited_text_on_its_own_line_is_not_a_lead_in():
    result = verify_answer(
        raw(
            AnswerBlock("Saturday deploys need no approval at all\n"),
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
        ),
        CHUNKS,
    )
    assert not result.verified and result.claims[0].status == "unsupported"


def test_off_topic_lead_in_lowers_the_overlap():
    # A lead-in is not waved through: its words count against the cited text. Overlap is a
    # lexical signal, so a short lead-in lowers the score without always crossing the
    # threshold; a longer off-topic one is flagged "weak".
    cited = AnswerBlock("deploys are allowed Monday to Thursday.", [cite()])
    alone = verify_answer(raw(cited), CHUNKS).claims[0]
    short = verify_answer(
        raw(AnswerBlock("Saturday and Sunday releases need no sign-off from anyone, while "), cited), CHUNKS
    ).claims[0]
    long = verify_answer(
        raw(
            AnswerBlock(
                "Saturday and Sunday releases need no sign-off from anyone on the team, "
                "and neither do hotfixes or config changes, while "
            ),
            cited,
        ),
        CHUNKS,
    ).claims[0]
    assert alone.overlap > short.overlap > long.overlap
    assert long.status == "weak"


def test_dropped_claim_takes_its_lead_in_with_it():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(" When you want to ship on a weekend, "),
            AnswerBlock("deploys run on Saturdays as well.", [cite(doc=5)]),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert [c.status for c in result.claims] == ["supported", "unsupported"]
    assert result.answer == "Deploys run Monday to Thursday.[1]"


FRIDAY_OPEN = "Friday deploys need written approval"  # cited, but the sentence goes on


def test_sentence_ending_after_cited_text_is_part_of_the_claim():
    # p-ack-time: cited "10 minutes to ack" + uncited " before it goes further up."
    tail = " from the on-call engineering manager."
    result = verify_answer(
        raw(AnswerBlock(FRIDAY_OPEN, [cite_friday()]), AnswerBlock(tail + "\n\nNext:\n")),
        CHUNKS,
    )
    assert result.verified and len(result.claims) == 1
    assert result.claims[0].claim == FRIDAY_OPEN + tail.rstrip()
    assert result.answer == FRIDAY_OPEN + tail + "[1]\n\nNext:"


def test_lead_in_and_ending_around_one_cited_block():
    result = verify_answer(
        raw(
            AnswerBlock("If you want to ship at the end of the week, "),
            AnswerBlock("Friday deploys need written approval", [cite_friday()]),
            AnswerBlock(" from the on-call engineering manager."),
        ),
        CHUNKS,
    )
    assert result.verified and len(result.claims) == 1
    assert result.claims[0].claim.startswith("If you want") and result.claims[0].claim.endswith("manager.")


def test_off_topic_ending_lowers_the_overlap():
    # An ending is not waved through either: u-password-rotation's ", and auto-install of
    # software updates." adds words the cited text does not have. As with lead-ins, a short
    # ending lowers the score and a longer off-topic one is flagged "weak".
    def claims_with(ending):
        blocks = raw(AnswerBlock(FRIDAY_OPEN, [cite_friday()]), AnswerBlock(ending))
        return verify_answer(blocks, CHUNKS).claims

    alone = claims_with(".")[0]  # "." is not substantive, so nothing is joined
    short = claims_with(", and so do weekend hotfixes and config changes.")
    long = claims_with(
        ", and so do weekend hotfixes, config changes, schema migrations, feature flag rollouts "
        "and dependency upgrades by anyone on the platform team."
    )
    assert len(short) == len(long) == 1
    assert alone.overlap > short[0].overlap > long[0].overlap
    assert long[0].status == "weak"


def test_only_the_first_sentence_is_taken_as_an_ending():
    result = verify_answer(
        raw(
            AnswerBlock(FRIDAY_OPEN, [cite_friday()]),
            AnswerBlock(
                " from the on-call engineering manager. Saturday deploys are always fine for everyone."
            ),
        ),
        CHUNKS,
    )
    assert [c.status for c in result.claims] == ["supported", "unsupported"]
    assert result.claims[1].claim == "Saturday deploys are always fine for everyone."


def test_no_ending_after_a_finished_sentence_or_a_line_break():
    after_period = verify_answer(
        raw(
            AnswerBlock(FRIDAY_OPEN + ".", [cite_friday()]),
            AnswerBlock(" Saturday deploys are always fine for everyone."),
        ),
        CHUNKS,
    )
    next_line = verify_answer(
        raw(
            AnswerBlock(FRIDAY_OPEN, [cite_friday()]),
            AnswerBlock("\nSaturday deploys are always fine for everyone."),
        ),
        CHUNKS,
    )
    for result in (after_period, next_line):
        assert [c.status for c in result.claims] == ["supported", "unsupported"]


def test_dropped_claim_takes_its_ending_with_it():
    result = verify_answer(
        raw(
            AnswerBlock("Deploys run Monday to Thursday.", [cite()]),
            AnswerBlock(" "),
            AnswerBlock("Deploys also run on Saturdays", [cite(doc=5)]),
            AnswerBlock(" when the release manager is around.\n"),
        ),
        CHUNKS,
        drop_unsupported=True,
    )
    assert [c.status for c in result.claims] == ["supported", "unsupported"]
    assert result.answer == "Deploys run Monday to Thursday.[1]"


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


def test_not_found_in_the_language_of_the_question():
    reply = "No encontré esto en la documentación interna."
    result = verify_answer(
        raw(AnswerBlock(f"{NOT_FOUND_TAG} {reply} Pero seguro que cuesta 500 USD al mes.")), CHUNKS
    )
    assert not result.answerable and not result.gap and result.claims == []
    assert result.answer == reply  # without the tag or the unchecked sentence after it
    assert verify_answer(raw(AnswerBlock(NOT_FOUND_TAG)), CHUNKS).answer == NOT_FOUND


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
    # The verifier recognises these exact tags, so the prompt must ask for them verbatim.
    assert kwargs["system"] == SYSTEM_PROMPT
    assert NOT_FOUND_TAG in SYSTEM_PROMPT and GAP_TAG in SYSTEM_PROMPT
    assert "in the language of the question" in SYSTEM_PROMPT


def test_api_key_from_settings_reaches_the_client(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=test-key-from-dotenv\n", encoding="utf-8")
    gen = ClaudeGenerator(Settings(_env_file=env))
    assert gen.client.api_key == "test-key-from-dotenv"

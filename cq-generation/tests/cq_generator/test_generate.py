import pytest
from scripted_chat import generated, scripted_chat

from cq_generator.config import GENERATE_MAX_TOKENS, PROMPTS_DIR
from cq_generator.errors import CQLLMError
from cq_generator.generate import generate_cqs
from cq_generator.models import GeneratedCQs, QAPair, SourceParagraph

PARAGRAPH = SourceParagraph(
    heading_path=["Chapter 1", "Fires"], text="The K9 howitzer fires up to 40 km."
)
PAIR = QAPair(question="What is the firing range of the K9 howitzer?", answer="40 km")


def test_generate_cqs_returns_the_pairs_of_the_response() -> None:
    chat = scripted_chat(generate=[generated(PAIR)])

    result = generate_cqs(PARAGRAPH, chat)

    assert result == [PAIR], f"got {result}"


def test_generate_cqs_sends_heading_path_and_paragraph() -> None:
    chat = scripted_chat(generate=[generated(PAIR)])

    generate_cqs(PARAGRAPH, chat)

    expected = "HEADING PATH\nChapter 1 > Fires\n---\nPARAGRAPH\nThe K9 howitzer fires up to 40 km."
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


def test_generate_cqs_marks_a_paragraph_without_headings() -> None:
    chat = scripted_chat(generate=[generated(PAIR)])

    generate_cqs(PARAGRAPH.model_copy(update={"heading_path": []}), chat)

    assert chat.calls[0].human.startswith("HEADING PATH\n(none)\n---\n"), (
        f"got {chat.calls[0].human!r}"
    )


def test_generate_cqs_allows_an_empty_list() -> None:
    chat = scripted_chat(generate=[generated()])

    result = generate_cqs(PARAGRAPH, chat)

    assert result == [], f"got {result}"


def test_generate_cqs_uses_the_generate_token_limit() -> None:
    chat = scripted_chat(generate=[generated(PAIR)])

    generate_cqs(PARAGRAPH, chat)

    assert chat.calls[0].max_tokens == GENERATE_MAX_TOKENS, f"got {chat.calls[0].max_tokens}"


def test_generate_format_names_every_response_field() -> None:
    text = (PROMPTS_DIR / "generate.format.txt").read_text(encoding="utf-8")

    for name in [*GeneratedCQs.model_fields, *QAPair.model_fields]:
        assert name in text, f"generate format does not name {name}"


def test_generate_instructions_leave_the_output_format_to_the_format_file() -> None:
    text = (PROMPTS_DIR / "generate.instructions.txt").read_text(encoding="utf-8")

    assert "JSON" not in text, "instructions name the JSON format"
    assert '"questions"' not in text, "instructions name the response key"


def test_generate_cqs_raises_after_two_unparseable_answers() -> None:
    chat = scripted_chat(generate=['{"questions": "secret"}', '{"questions": "secret"}'])

    with pytest.raises(CQLLMError, match="generate returned no parseable object") as raised:
        generate_cqs(PARAGRAPH, chat)

    assert "secret" not in str(raised.value), f"message leaked: {raised.value}"
    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"


def test_generate_cqs_closes_a_runaway_stream_without_asking_again() -> None:
    looping = '{"questions": [' + ", ".join([PAIR.model_dump_json()] * 40)
    chat = scripted_chat(generate=[looping, generated(PAIR)])

    with pytest.raises(CQLLMError, match="generate kept writing past a valid answer"):
        generate_cqs(PARAGRAPH, chat)

    assert chat.closed == 1, "the stream was not closed"
    assert len(chat.calls) == 1, f"calls were {chat.calls}"

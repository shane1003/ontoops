import pytest
from scripted_chat import scripted_chat, split_into

from cq_generator.config import PROMPTS_DIR
from cq_generator.models import QAPair, Rephrased, RephraseRequest, SplitCQs
from cq_generator.repairs import rephrase, split

PAIR = QAPair(question="What is the firing range of the K9 howitzer?", answer="40 km")
REQUEST = RephraseRequest(
    pair=QAPair(question="What is its firing range?", answer="40 km"),
    reason="'its' has no antecedent",
    paragraph_text="The K9 howitzer fires up to 40 km.",
)
FIRST = QAPair(question="What is the firing range of the K9 howitzer?", answer="40 km")
SECOND = QAPair(question="What is the caliber of the K9 howitzer?", answer="155 mm")


def test_rephrase_returns_the_rephrased_pair() -> None:
    chat = scripted_chat(rephrase=[Rephrased(question=FIRST.question, answer="40 km")])

    result = rephrase(REQUEST, chat)

    assert result == FIRST, f"got {result}"


def test_rephrase_keeps_the_original_answer_when_the_answer_is_null() -> None:
    chat = scripted_chat(rephrase=[Rephrased(question=FIRST.question, answer=None)])

    result = rephrase(REQUEST, chat)

    assert result is not None, "rephrase returned None"
    assert result.answer == "40 km", f"answer was {result.answer!r}"


def test_rephrase_returns_none_when_the_question_is_null() -> None:
    chat = scripted_chat(rephrase=[Rephrased(question=None, answer=None)])

    result = rephrase(REQUEST, chat)

    assert result is None, f"got {result}"


def test_rephrase_returns_none_when_the_question_is_unchanged() -> None:
    chat = scripted_chat(rephrase=[Rephrased(question=REQUEST.pair.question, answer=None)])

    result = rephrase(REQUEST, chat)

    assert result is None, f"got {result}"


def test_rephrase_sends_question_answer_reason_and_paragraph() -> None:
    chat = scripted_chat(rephrase=[Rephrased(question=FIRST.question, answer="40 km")])

    rephrase(REQUEST, chat)

    expected = (
        "QUESTION\nWhat is its firing range?\n---\nANSWER\n40 km\n---\n"
        "REASON\n'its' has no antecedent\n---\nPARAGRAPH\nThe K9 howitzer fires up to 40 km."
    )
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


def test_split_returns_every_atomic_pair() -> None:
    chat = scripted_chat(split=[split_into(FIRST, SECOND)])

    result = split(PAIR, chat)

    assert result == [FIRST, SECOND], f"got {result}"


def test_split_returns_an_empty_list_when_the_model_cannot_split() -> None:
    chat = scripted_chat(split=[split_into()])

    result = split(PAIR, chat)

    assert result == [], f"got {result}"


def test_split_treats_a_single_question_as_not_split() -> None:
    chat = scripted_chat(split=[split_into(PAIR)])

    result = split(PAIR, chat)

    assert result == [], f"got {result}"


def test_split_sends_question_and_answer_only() -> None:
    chat = scripted_chat(split=[split_into(FIRST, SECOND)])

    split(PAIR, chat)

    expected = f"QUESTION\n{PAIR.question}\n---\nANSWER\n{PAIR.answer}"
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("rephrase", [*Rephrased.model_fields]),
        ("split", [*SplitCQs.model_fields, *QAPair.model_fields]),
    ],
)
def test_repair_formats_name_every_response_field(name: str, fields: list[str]) -> None:
    text = (PROMPTS_DIR / f"{name}.format.txt").read_text(encoding="utf-8")

    for field in fields:
        assert field in text, f"{name} format does not name {field}"


@pytest.mark.parametrize("name", ["rephrase", "split"])
def test_repair_instructions_leave_the_output_format_to_the_format_file(name: str) -> None:
    text = (PROMPTS_DIR / f"{name}.instructions.txt").read_text(encoding="utf-8")

    assert "JSON" not in text, f"{name} instructions name the JSON format"
    assert '"question' not in text, f"{name} instructions name a response key"

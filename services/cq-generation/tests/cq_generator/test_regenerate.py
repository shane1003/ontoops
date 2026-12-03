import pytest
from pydantic import BaseModel
from scripted_chat import scripted_chat

from cq_generator.config import PROMPTS_DIR
from cq_generator.errors import CQLLMError
from cq_generator.models import FeedbackRequest, QAPair, ReanswerResult
from cq_generator.regenerate import reanswer, rewrite

REQUEST = FeedbackRequest(
    pair=QAPair(question="What is the range?", answer="40 km"),
    feedback="Name the weapon.",
    paragraph_text="The K9 howitzer fires up to 40 km.",
)
REVISED = QAPair(question="What is the firing range of the K9 howitzer?", answer="40 km")
EXPECTED_HUMAN = (
    "QUESTION\nWhat is the range?\n---\nANSWER\n40 km\n---\n"
    "FEEDBACK\nName the weapon.\n---\nPARAGRAPH\nThe K9 howitzer fires up to 40 km."
)


def test_rewrite_returns_the_revised_pair() -> None:
    chat = scripted_chat(rewrite=[REVISED])

    result = rewrite(REQUEST, chat)

    assert result == REVISED, f"got {result}"


def test_rewrite_fails_on_a_blank_answer_after_asking_twice() -> None:
    blank = '{"question": "What is the firing range of the K9 howitzer?", "answer": " "}'
    chat = scripted_chat(rewrite=[blank, blank])
    with pytest.raises(CQLLMError, match="rewrite returned no parseable object"):
        rewrite(REQUEST, chat)


def test_rewrite_sends_question_answer_feedback_and_paragraph() -> None:
    chat = scripted_chat(rewrite=[REVISED])

    rewrite(REQUEST, chat)

    assert chat.calls[0].human == EXPECTED_HUMAN, f"got {chat.calls[0].human!r}"


def test_rewrite_marks_missing_feedback() -> None:
    chat = scripted_chat(rewrite=[REVISED])

    rewrite(REQUEST.model_copy(update={"feedback": ""}), chat)

    assert "FEEDBACK\n(none given)\n---" in chat.calls[0].human, f"got {chat.calls[0].human!r}"


def test_reanswer_keeps_the_original_question() -> None:
    chat = scripted_chat(reanswer=[ReanswerResult(answer="up to 40 km")])

    result = reanswer(REQUEST, chat)

    expected = QAPair(question="What is the range?", answer="up to 40 km")
    assert result == expected, f"got {result}"


def test_reanswer_sends_the_same_sections_as_rewrite() -> None:
    chat = scripted_chat(reanswer=[ReanswerResult(answer="up to 40 km")])

    reanswer(REQUEST, chat)

    assert chat.calls[0].human == EXPECTED_HUMAN, f"got {chat.calls[0].human!r}"


@pytest.mark.parametrize(("name", "model"), [("rewrite", QAPair), ("reanswer", ReanswerResult)])
def test_regenerate_formats_name_every_response_field(name: str, model: type[BaseModel]) -> None:
    text = (PROMPTS_DIR / f"{name}.format.txt").read_text(encoding="utf-8")

    for field in model.model_fields:
        assert field in text, f"{name} format does not name {field}"


@pytest.mark.parametrize("name", ["rewrite", "reanswer"])
def test_regenerate_instructions_leave_the_output_format_to_the_format_file(name: str) -> None:
    text = (PROMPTS_DIR / f"{name}.instructions.txt").read_text(encoding="utf-8")

    assert "JSON" not in text, f"{name} instructions name the JSON format"

import pytest
from pydantic import BaseModel, ValidationError

from llm.text import Text, TextOrNone


class Answer(BaseModel):
    required: Text
    optional: TextOrNone = None
    items: list[Text] = []


def test_text_strips_the_answer() -> None:
    answer = Answer(required=" zone ", optional=" note ", items=[" a "])
    assert (answer.required, answer.optional, answer.items) == ("zone", "note", ["a"]), answer


def test_text_turns_nul_into_a_space() -> None:
    assert Answer(required="zo\x00ne\x00").required == "zo ne"


@pytest.mark.parametrize("blank", ["", "  ", "\n", "\x00"])
def test_a_blank_required_text_fails(blank: str) -> None:
    with pytest.raises(ValidationError):
        Answer(required=blank)


def test_a_blank_list_item_fails() -> None:
    with pytest.raises(ValidationError):
        Answer(required="zone", items=["a", " "])


@pytest.mark.parametrize("blank", ["", "  ", "\x00", None])
def test_a_blank_optional_text_becomes_none(blank: str | None) -> None:
    assert Answer(required="zone", optional=blank).optional is None

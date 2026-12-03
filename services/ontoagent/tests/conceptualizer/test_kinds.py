import uuid

import pytest
from fake_models import keyed_chat, kind_key, kinds_output
from langchain_core.exceptions import OutputParserException

from conceptualizer.config import PROMPTS
from conceptualizer.errors import KindLLMError
from conceptualizer.kinds import label_kinds
from conceptualizer.models import KindRequest, ListedTriple

MAX_TOKENS = 2000
HEADING_PATH = ["Chapter 6 Offense", "Deliberate Attack"]
TEXT = "A deliberate attack is an attack the commander plans in detail."
IS_ATTACK = ListedTriple(
    triple_id=uuid.uuid4(), subject="deliberate attack", predicate="be", object="attack"
)
PLANS = ListedTriple(
    triple_id=uuid.uuid4(), subject="commander", predicate="plan", object="deliberate attack"
)
REQUEST = KindRequest(heading_path=HEADING_PATH, text=TEXT, triples=[IS_ATTACK, PLANS])
KEY = kind_key(HEADING_PATH, TEXT)


def test_label_kinds_sends_the_passage_then_the_numbered_triples() -> None:
    chat = keyed_chat({KEY: [kinds_output("intensional", "intensional")]})
    label_kinds(REQUEST, chat)
    expected = (
        f"Chapter 6 Offense\nDeliberate Attack\n{TEXT}\n\n"
        "1. deliberate attack | be | attack\n"
        "2. commander | plan | deliberate attack"
    )
    call = chat.calls[0]
    assert call.human == expected, f"message was {call.human!r}"
    assert call.system == PROMPTS.system("label_kinds"), "system prompt differs"
    assert call.max_tokens == MAX_TOKENS, f"max_tokens was {call.max_tokens}"


def test_label_kinds_sends_only_the_text_under_no_heading() -> None:
    chat = keyed_chat({TEXT: [kinds_output("intensional")]})
    label_kinds(KindRequest(heading_path=[], text=TEXT, triples=[IS_ATTACK]), chat)
    human = chat.calls[0].human
    assert human == f"{TEXT}\n\n1. deliberate attack | be | attack", f"message was {human!r}"


def test_label_kinds_returns_one_kind_per_triple_in_order() -> None:
    chat = keyed_chat({KEY: [kinds_output("intensional", "other")]})
    kinds = label_kinds(REQUEST, chat)
    assert kinds == ["intensional", "other"], f"kinds were {kinds}"


@pytest.mark.parametrize(
    "answer",
    [
        '{"kinds": [{"n": 1, "kind": "intensional"}]}',
        '{"kinds": [{"n": 1, "kind": "intensional"}, {"n": 2, "kind": "other"},'
        ' {"n": 3, "kind": "other"}]}',
        '{"kinds": [{"n": 2, "kind": "other"}, {"n": 1, "kind": "intensional"}]}',
    ],
)
def test_label_kinds_rejects_an_answer_that_does_not_label_each_triple_once(answer: str) -> None:
    with pytest.raises(KindLLMError) as raised:
        label_kinds(REQUEST, keyed_chat({KEY: [answer]}))
    assert str(raised.value) == "label_kinds did not label each triple once in order", (
        f"message was {raised.value}"
    )


def test_label_kinds_wraps_an_unknown_kind_without_leaking_it() -> None:
    answer = '{"kinds": [{"n": 1, "kind": "definitional"}, {"n": 2, "kind": "other"}]}'
    with pytest.raises(KindLLMError) as raised:
        label_kinds(REQUEST, keyed_chat({KEY: [answer, answer]}))
    assert str(raised.value) == "label_kinds returned no parseable object", (
        f"message was {raised.value}"
    )
    assert "definitional" not in str(raised.value), "the model output leaked"
    cause = raised.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause {cause!r}"

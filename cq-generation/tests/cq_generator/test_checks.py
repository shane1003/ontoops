from collections.abc import Callable

import pytest
from langchain_core.language_models import BaseChatModel
from scripted_chat import fails, passes, scripted_chat

from cq_generator.checks import check_composite_answer, check_composite_question, check_ill_posed
from cq_generator.config import CHECK_MAX_TOKENS, PROMPTS_DIR
from cq_generator.errors import CQLLMError
from cq_generator.models import CheckVerdict, QAPair

PAIR = QAPair(question="What is the firing range of the K9 howitzer?", answer="40 km")
CHECKS = [
    (check_ill_posed, "check_ill_posed"),
    (check_composite_question, "check_composite_question"),
    (check_composite_answer, "check_composite_answer"),
]
NAMES = [name for _, name in CHECKS]


def test_check_ill_posed_sends_question_and_answer() -> None:
    chat = scripted_chat(check_ill_posed=[passes()])

    check_ill_posed(PAIR, chat)

    expected = f"QUESTION\n{PAIR.question}\n---\nANSWER\n{PAIR.answer}"
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


def test_check_composite_question_sends_the_question_only() -> None:
    chat = scripted_chat(check_composite_question=[passes()])

    check_composite_question(PAIR, chat)

    expected = f"QUESTION\n{PAIR.question}"
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


def test_check_composite_answer_sends_the_answer_only() -> None:
    chat = scripted_chat(check_composite_answer=[passes()])

    check_composite_answer(PAIR, chat)

    expected = f"ANSWER\n{PAIR.answer}"
    assert chat.calls[0].human == expected, f"got {chat.calls[0].human!r}"


@pytest.mark.parametrize(("check", "name"), CHECKS)
def test_checks_return_the_verdict(
    check: Callable[[QAPair, BaseChatModel], CheckVerdict], name: str
) -> None:
    chat = scripted_chat(**{name: [fails("two things")]})

    verdict = check(PAIR, chat)

    assert verdict == CheckVerdict(defective=True, reason="two things"), f"got {verdict}"


@pytest.mark.parametrize(("check", "name"), CHECKS)
def test_checks_use_the_check_token_limit(
    check: Callable[[QAPair, BaseChatModel], CheckVerdict], name: str
) -> None:
    chat = scripted_chat(**{name: [passes()]})

    check(PAIR, chat)

    assert chat.calls[0].max_tokens == CHECK_MAX_TOKENS, f"got {chat.calls[0].max_tokens}"


@pytest.mark.parametrize("name", NAMES)
def test_check_formats_name_every_response_field(name: str) -> None:
    text = (PROMPTS_DIR / f"{name}.format.txt").read_text(encoding="utf-8")

    for field in CheckVerdict.model_fields:
        assert field in text, f"{name} format does not name {field}"


@pytest.mark.parametrize("name", NAMES)
def test_check_instructions_leave_the_output_format_to_the_format_file(name: str) -> None:
    text = (PROMPTS_DIR / f"{name}.instructions.txt").read_text(encoding="utf-8")

    assert "JSON" not in text, f"{name} instructions name the JSON format"
    assert '"defective"' not in text, f"{name} instructions name the response key"


def test_checks_raise_after_two_unparseable_answers() -> None:
    chat = scripted_chat(check_ill_posed=['{"defective": "maybe"}', '{"defective": "maybe"}'])

    with pytest.raises(CQLLMError, match="check_ill_posed returned no parseable object"):
        check_ill_posed(PAIR, chat)

    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"

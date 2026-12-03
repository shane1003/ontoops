import httpx2
import openai
import pytest
from fake_chat import (
    ACCEPT_OUTPUT,
    NO_VERDICT_OUTPUT,
    NO_VERDICT_REASON,
    REJECT_OUTPUT,
    triple_chat,
    triple_key,
)
from langchain_core.exceptions import OutputParserException

from terminologizer.config import CHECK_MAX_TOKENS, PROMPTS
from terminologizer.errors import GroundedCheckLLMError
from terminologizer.grounding import GROUNDED_FAILURE, check_grounded
from terminologizer.models import GroundedVerdict, GroundingRequest, SourceParagraph, Triple

PARAGRAPH = SourceParagraph(
    heading_path=["Chapter 2 Functional Tactics", "Defensive Zones"],
    text="The security zone is a geographical area.",
)
TRIPLE = Triple(subject="security zone", predicate="be", object="geographical area")
REQUEST = GroundingRequest(paragraph=PARAGRAPH, triple=TRIPLE)
LLM_URL = "http://litellm.test/v1/chat/completions"


def test_check_grounded_returns_an_accepting_verdict() -> None:
    chat = triple_chat({triple_key(TRIPLE): [ACCEPT_OUTPUT]})
    verdict = check_grounded(REQUEST, chat)
    expected = GroundedVerdict.model_validate_json(ACCEPT_OUTPUT)
    assert verdict == expected, f"verdict was {verdict}"


def test_check_grounded_returns_a_rejecting_verdict() -> None:
    chat = triple_chat({triple_key(TRIPLE): [REJECT_OUTPUT]})
    verdict = check_grounded(REQUEST, chat)
    assert verdict.grounded is False, f"grounded was {verdict.grounded}"


def test_check_grounded_sends_paragraph_section_then_triple() -> None:
    chat = triple_chat({triple_key(TRIPLE): [ACCEPT_OUTPUT]})
    check_grounded(REQUEST, chat)
    expected = (
        "PARAGRAPH\nThe security zone is a geographical area.\n---\n"
        "SECTION\nChapter 2 Functional Tactics\nDefensive Zones\n---\n"
        "SUBJECT\nsecurity zone\n---\n"
        "PREDICATE\nbe\n---\n"
        "OBJECT\ngeographical area"
    )
    assert chat.calls[0].human == expected, f"human message was {chat.calls[0].human!r}"


def test_check_grounded_marks_a_paragraph_without_headings() -> None:
    chat = triple_chat({triple_key(TRIPLE): [ACCEPT_OUTPUT]})
    request = REQUEST.model_copy(
        update={"paragraph": PARAGRAPH.model_copy(update={"heading_path": []})}
    )
    check_grounded(request, chat)
    human = chat.calls[0].human
    assert "\n---\nSECTION\n(none)\n---\n" in human, f"human message was {human!r}"


def test_check_grounded_sends_the_pinned_system_prompt() -> None:
    chat = triple_chat({triple_key(TRIPLE): [ACCEPT_OUTPUT]})
    check_grounded(REQUEST, chat)
    assert chat.calls[0].system == PROMPTS.system("check_grounded"), (
        "system message is not the prompt"
    )


def test_check_grounded_passes_the_check_token_limit() -> None:
    chat = triple_chat({triple_key(TRIPLE): [ACCEPT_OUTPUT]})
    check_grounded(REQUEST, chat)
    assert chat.calls[0].max_tokens == CHECK_MAX_TOKENS, (
        f"max_tokens was {chat.calls[0].max_tokens}"
    )


def test_check_grounded_wraps_key_drift_without_leaking_it() -> None:
    chat = triple_chat({triple_key(TRIPLE): [NO_VERDICT_OUTPUT, NO_VERDICT_OUTPUT]})
    with pytest.raises(GroundedCheckLLMError, match=GROUNDED_FAILURE) as excinfo:
        check_grounded(REQUEST, chat)
    assert NO_VERDICT_REASON not in str(excinfo.value), "model output leaked into the error message"
    assert isinstance(excinfo.value.__cause__, OutputParserException), (
        f"cause was {excinfo.value.__cause__!r}"
    )


def test_check_grounded_wraps_non_json_output() -> None:
    chat = triple_chat({triple_key(TRIPLE): ["The paragraph states it."] * 2})
    with pytest.raises(GroundedCheckLLMError, match=GROUNDED_FAILURE):
        check_grounded(REQUEST, chat)


def test_check_grounded_lets_transport_errors_propagate() -> None:
    timeout = openai.APITimeoutError(request=httpx2.Request("POST", LLM_URL))
    chat = triple_chat({triple_key(TRIPLE): [timeout]})
    with pytest.raises(openai.APITimeoutError):
        check_grounded(REQUEST, chat)

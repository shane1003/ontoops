import httpx2
import openai
import pytest
from fake_chat import (
    BE_KEY_OUTPUT,
    BE_KEY_SUBJECT,
    COVERING_FORCE,
    REFERENCE_SPANS,
    paragraph_chat,
    triples_json,
)
from langchain_core.exceptions import OutputParserException

from llm.fuse import RunawayOutput
from terminologizer.config import MAP_MAX_TOKENS, PROMPTS
from terminologizer.errors import TripleMapLLMError
from terminologizer.mapping import MAP_FAILURE, map_triples
from terminologizer.models import SourceParagraph, Triple, Triples

PARAGRAPH = SourceParagraph(
    heading_path=["Chapter 2 Functional Tactics", "Defensive Zones"],
    text="The security zone is a geographical area.",
)
TRIPLE = Triple(subject="security zone", predicate="be", object="geographical area")
NO_ANNOTATION_OUTPUT = (
    '{"triples":[{"subject":"security zone","predicate":"be","object":"geographical area"}]}'
)
LLM_URL = "http://litellm.test/v1/chat/completions"


def test_map_triples_returns_the_triples_in_response_order() -> None:
    second = Triple(subject="security zone", predicate="lie forward of", object="main battle area")
    chat = paragraph_chat({PARAGRAPH.text: [triples_json(TRIPLE, second)]})
    result = map_triples(PARAGRAPH, chat)
    assert result.triples == [TRIPLE, second], f"triples out of order or altered: {result}"


def test_map_triples_returns_annotation_and_unmapped_in_order() -> None:
    chat = paragraph_chat(
        {PARAGRAPH.text: [triples_json(COVERING_FORCE, TRIPLE, unmapped=REFERENCE_SPANS)]}
    )
    result = map_triples(PARAGRAPH, chat)
    assert result.triples == [COVERING_FORCE, TRIPLE], f"triples out of order: {result.triples}"
    assert result.triples[0].annotation == COVERING_FORCE.annotation, "annotation was altered"
    assert result.unmapped == list(REFERENCE_SPANS), f"spans out of order: {result.unmapped}"


def test_map_triples_defaults_annotation_and_unmapped_when_absent() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [NO_ANNOTATION_OUTPUT]})
    result = map_triples(PARAGRAPH, chat)
    assert result == Triples(triples=[TRIPLE], unmapped=[]), f"defaults not applied: {result}"
    assert result.triples[0].annotation is None, f"annotation was {result.triples[0].annotation!r}"


EMPTY_OBJECT_OUTPUT = (
    '{"triples":[{"subject":"Supply lines","predicate":"lengthen","object":" "}],"unmapped":[]}'
)


def test_map_triples_rejects_an_empty_object_after_asking_twice() -> None:
    # ADP: a verb used without an object came back as a triple with an empty object.
    chat = paragraph_chat({PARAGRAPH.text: [EMPTY_OBJECT_OUTPUT, EMPTY_OBJECT_OUTPUT]})
    with pytest.raises(TripleMapLLMError, match=MAP_FAILURE):
        map_triples(PARAGRAPH, chat)
    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"


def test_map_triples_strips_the_slots_and_nulls_an_empty_annotation() -> None:
    output = (
        '{"triples":[{"subject":" security zone ","predicate":"extends","object":"FEBA",'
        '"annotation":"  "}],"unmapped":[]}'
    )
    result = map_triples(PARAGRAPH, paragraph_chat({PARAGRAPH.text: [output]}))
    triple = result.triples[0]
    assert (triple.subject, triple.annotation) == ("security zone", None), f"triple was {triple}"


def test_map_triples_sends_paragraph_then_section() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [triples_json(TRIPLE)]})
    map_triples(PARAGRAPH, chat)
    expected = (
        "PARAGRAPH\nThe security zone is a geographical area.\n---\n"
        "SECTION\nChapter 2 Functional Tactics\nDefensive Zones"
    )
    assert chat.calls[0].human == expected, f"human message was {chat.calls[0].human!r}"


def test_map_triples_marks_a_paragraph_without_headings() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [triples_json(TRIPLE)]})
    map_triples(PARAGRAPH.model_copy(update={"heading_path": []}), chat)
    human = chat.calls[0].human
    assert human.endswith("\n---\nSECTION\n(none)"), f"human message was {human!r}"


def test_map_triples_sends_the_map_triples_system_prompt() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [triples_json(TRIPLE)]})
    map_triples(PARAGRAPH, chat)
    assert chat.calls[0].system == PROMPTS.system("map_triples"), "system message is not the prompt"


def test_map_triples_passes_the_map_token_limit() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [triples_json(TRIPLE)]})
    map_triples(PARAGRAPH, chat)
    assert chat.calls[0].max_tokens == MAP_MAX_TOKENS, f"max_tokens was {chat.calls[0].max_tokens}"


def test_map_triples_allows_an_empty_list() -> None:
    chat = paragraph_chat({PARAGRAPH.text: ['{"triples": []}']})
    result = map_triples(PARAGRAPH, chat)
    assert result == Triples(triples=[], unmapped=[]), f"expected no triples, got {result}"


def test_map_triples_wraps_the_be_key_output_without_leaking_it() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]})
    with pytest.raises(TripleMapLLMError, match=MAP_FAILURE) as excinfo:
        map_triples(PARAGRAPH, chat)
    assert BE_KEY_SUBJECT not in str(excinfo.value), "model output leaked into the error message"
    assert isinstance(excinfo.value.__cause__, OutputParserException), (
        f"cause was {excinfo.value.__cause__!r}"
    )


def test_map_triples_wraps_non_json_output() -> None:
    chat = paragraph_chat({PARAGRAPH.text: ["Here are the triples: none"] * 2})
    with pytest.raises(TripleMapLLMError, match=MAP_FAILURE):
        map_triples(PARAGRAPH, chat)


def test_map_triples_asks_again_after_an_unparseable_answer() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [BE_KEY_OUTPUT, triples_json(TRIPLE)]})
    result = map_triples(PARAGRAPH, chat)
    assert result == Triples(triples=[TRIPLE], unmapped=[]), f"result was {result}"
    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"
    assert chat.calls[1].max_tokens == MAP_MAX_TOKENS, "the second attempt lost the token limit"


def test_map_triples_raises_after_two_unparseable_answers() -> None:
    chat = paragraph_chat({PARAGRAPH.text: [BE_KEY_OUTPUT, BE_KEY_OUTPUT, triples_json(TRIPLE)]})
    with pytest.raises(TripleMapLLMError, match=MAP_FAILURE):
        map_triples(PARAGRAPH, chat)
    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"


def test_map_triples_closes_a_runaway_stream_without_asking_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    looping = '{"triples": [' + ", ".join([TRIPLE.model_dump_json()] * 40)
    chat = paragraph_chat({PARAGRAPH.text: [looping, triples_json(TRIPLE)]})
    with pytest.raises(TripleMapLLMError, match=MAP_FAILURE) as excinfo:
        map_triples(PARAGRAPH, chat)
    streamed = "".join(chat.streamed)
    cause = excinfo.value.__cause__
    assert isinstance(cause, RunawayOutput), f"cause was {cause!r}"
    assert cause.llm_output == streamed[-300:], f"tail was {cause.llm_output!r}"
    assert chat.closed == 1, "the stream was not closed"
    assert len(streamed) < len(looping), "the whole answer was read"
    assert len(chat.calls) == 1, "a runaway answer was asked again"
    assert "map_triples ran away" in caplog.text, f"log was {caplog.text!r}"


def test_map_triples_lets_transport_errors_propagate() -> None:
    timeout = openai.APITimeoutError(request=httpx2.Request("POST", LLM_URL))
    chat = paragraph_chat({PARAGRAPH.text: [timeout]})
    with pytest.raises(openai.APITimeoutError):
        map_triples(PARAGRAPH, chat)
    assert len(chat.calls) == 1, "a timeout was asked again"

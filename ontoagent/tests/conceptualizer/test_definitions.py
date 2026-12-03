import pytest
from fake_models import DRIFTED_CHOICE_OUTPUT, definition_key, definitions_output, keyed_chat
from langchain_core.exceptions import OutputParserException

from conceptualizer.config import DEFINE_MAX_TOKENS, NO_SECTION, PROMPTS
from conceptualizer.definitions import DEFINE_FAILURE, DEFINE_PREDICATES, define_predicates
from conceptualizer.errors import DefinitionLLMError
from conceptualizer.models import AnnotatedTriple, Definition, DefinitionRequest, Definitions

HEADING_PATH = ["Chapter 2 Functional Tactics", "Defensive Zones"]
SOURCE_TEXT = (
    "The security zone is a geographical area. The main battle area extends from the FEBA."
)
SECURITY_ZONE = AnnotatedTriple(
    subject="security zone", predicate="be", object="geographical area", annotation=""
)
MAIN_BATTLE_AREA = AnnotatedTriple(
    subject="main battle area",
    predicate="extend from",
    object="FEBA",
    annotation="FEBA: forward edge of the battle area",
)
REQUEST = DefinitionRequest(
    heading_path=HEADING_PATH, text=SOURCE_TEXT, triples=[SECURITY_ZONE, MAIN_BATTLE_AREA]
)
KEY = definition_key(HEADING_PATH, SOURCE_TEXT)
ZONE_DEFINITION = "The subject is a kind of the object."
EXTENT_DEFINITION = "The subject reaches outward starting at the object."
EXTENT_NUMBER = len([SECURITY_ZONE, MAIN_BATTLE_AREA])
# The model answered with a sentence instead of a JSON object.
NOT_JSON_OUTPUT = "The subject reaches outward starting at the object."


def test_define_predicates_sends_section_paragraph_and_numbered_triples() -> None:
    chat = keyed_chat({KEY: [definitions_output(ZONE_DEFINITION, EXTENT_DEFINITION)]})
    define_predicates(REQUEST, chat)
    expected = (
        "SECTION\nChapter 2 Functional Tactics\nDefensive Zones\n---\nPARAGRAPH\n"
        + SOURCE_TEXT
        + "\n---\nTRIPLES\n1. security zone | be | geographical area\n"
        + "2. main battle area | extend from | FEBA  (FEBA: forward edge of the battle area)"
    )
    call = chat.calls[0]
    assert call.human == expected, f"message was {call.human!r}"
    assert call.system == PROMPTS.system(DEFINE_PREDICATES), "system prompt differs"
    assert call.max_tokens == DEFINE_MAX_TOKENS, f"max_tokens was {call.max_tokens}"


def test_define_predicates_writes_none_for_a_paragraph_under_no_heading() -> None:
    request = REQUEST.model_copy(update={"heading_path": []})
    key = definition_key([], SOURCE_TEXT)
    chat = keyed_chat({key: [definitions_output(ZONE_DEFINITION, EXTENT_DEFINITION)]})
    define_predicates(request, chat)
    human = chat.calls[0].human
    assert human.startswith(f"SECTION\n{NO_SECTION}\n---\nPARAGRAPH\n"), f"message {human!r}"


def test_define_predicates_returns_definitions_in_triple_order() -> None:
    answer = Definitions(
        definitions=[
            Definition(n=EXTENT_NUMBER, definition=EXTENT_DEFINITION),
            Definition(n=1, definition=ZONE_DEFINITION),
        ]
    ).model_dump_json()
    chat = keyed_chat({KEY: [answer]})
    result = define_predicates(REQUEST, chat)
    assert result == [ZONE_DEFINITION, EXTENT_DEFINITION], f"result was {result}"


def test_define_predicates_gives_an_empty_definition_for_a_missing_number() -> None:
    answer = Definitions(definitions=[Definition(n=EXTENT_NUMBER, definition=EXTENT_DEFINITION)])
    chat = keyed_chat({KEY: [answer.model_dump_json()]})
    result = define_predicates(REQUEST, chat)
    assert result == ["", EXTENT_DEFINITION], f"result was {result}"


def test_define_predicates_drops_a_number_outside_the_list() -> None:
    answer = definitions_output(ZONE_DEFINITION, EXTENT_DEFINITION, ZONE_DEFINITION)
    result = define_predicates(REQUEST, keyed_chat({KEY: [answer]}))
    assert len(result) == len(REQUEST.triples), f"result was {result}"
    assert result == [ZONE_DEFINITION, EXTENT_DEFINITION], f"result was {result}"


def test_define_predicates_wraps_non_json_without_leaking_it() -> None:
    chat = keyed_chat({KEY: [NOT_JSON_OUTPUT, NOT_JSON_OUTPUT]})
    with pytest.raises(DefinitionLLMError) as raised:
        define_predicates(REQUEST, chat)
    assert str(raised.value) == DEFINE_FAILURE, f"message was {raised.value}"
    assert NOT_JSON_OUTPUT not in str(raised.value), "the model output leaked"
    cause = raised.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause {cause!r}"


def test_define_predicates_wraps_key_drift() -> None:
    chat = keyed_chat({KEY: [DRIFTED_CHOICE_OUTPUT, DRIFTED_CHOICE_OUTPUT]})
    with pytest.raises(DefinitionLLMError) as raised:
        define_predicates(REQUEST, chat)
    cause = raised.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause {cause!r}"

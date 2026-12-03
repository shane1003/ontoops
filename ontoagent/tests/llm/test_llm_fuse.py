from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import ModelTimeoutError, OutputParserException
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, Field

from llm.fuse import FusedCall, RunawayOutput, blown, broken, fused


class Pair(BaseModel):
    question: str
    answer: str


class QueueChat(GenericFakeChatModel):
    """Streams each queued answer in whitespace-split chunks and records what callers did.

    Notes:
        kwargs keeps each call's keyword arguments, streamed every chunk a caller read and closed
        the streams a caller closed before their end.
    """

    answers: list[str | Exception]
    kwargs: list[dict[str, Any]] = Field(default_factory=list)
    streamed: list[str] = Field(default_factory=list)
    closed: int = 0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.kwargs.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        try:
            for chunk in super()._stream(messages, stop, run_manager, **kwargs):
                self.streamed.append(chunk.text)
                yield chunk
        except GeneratorExit:
            self.closed += 1
            raise


def queue_chat(*answers: str | Exception) -> QueueChat:
    return QueueChat(messages=iter([]), answers=list(answers))


def pair_call(max_items: int | None = None) -> FusedCall[Pair]:
    return FusedCall(
        name="echo",
        system="Echo the pair.",
        user="hello",
        schema=Pair,
        max_tokens=512,
        max_items=max_items,
    )


VALID = '{"question": "Who plans?", "answer": "Commanders plan."}'


def test_fused_returns_the_parsed_answer_in_json_mode() -> None:
    chat = queue_chat(VALID)
    result = fused(chat, pair_call())
    assert result == Pair(question="Who plans?", answer="Commanders plan."), f"got {result}"
    (sent,) = chat.kwargs
    sent_options = (sent["response_format"], sent["max_tokens"])
    assert sent_options == ({"type": "json_object"}, 512), f"sent {sent}"


def test_fused_asks_again_after_an_unparseable_answer() -> None:
    chat = queue_chat("not json", VALID)
    result = fused(chat, pair_call())
    assert result.question == "Who plans?", f"got {result}"
    assert chat.kwargs == [chat.kwargs[0]] * 2, f"calls were {chat.kwargs}"


def test_fused_raises_after_two_unparseable_answers() -> None:
    chat = queue_chat('{"question": "secret text"}', '{"question": "secret text"}', VALID)
    with pytest.raises(OutputParserException, match="echo returned no parseable object") as raised:
        fused(chat, pair_call())
    assert "secret text" not in str(raised.value), f"message leaked: {raised.value}"
    assert chat.kwargs == [chat.kwargs[0]] * 2, f"calls were {chat.kwargs}"


def test_fused_lets_model_errors_through_without_asking_again() -> None:
    chat = queue_chat(ModelTimeoutError("model call timed out"), VALID)
    with pytest.raises(ModelTimeoutError):
        fused(chat, pair_call())
    assert len(chat.kwargs) == 1, "a timeout was asked again"


def test_fused_closes_a_runaway_stream_without_asking_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    looping = '{"questions": [' + ", ".join([VALID] * 40)
    chat = queue_chat(looping, VALID)
    with pytest.raises(RunawayOutput, match="echo kept writing past a valid answer") as raised:
        fused(chat, pair_call(max_items=80))
    streamed = "".join(chat.streamed)
    assert raised.value.llm_output == streamed[-300:], f"tail was {raised.value.llm_output!r}"
    assert "Commanders" not in str(raised.value), f"message leaked: {raised.value}"
    assert chat.closed == 1, "the stream was not closed"
    assert len(streamed) < len(looping), "the whole answer was read"
    assert len(chat.kwargs) == 1, "a runaway answer was asked again"
    assert "echo ran away" in caplog.text, f"log was {caplog.text!r}"


TRIPLE = '{"subject": "commander", "predicate": "plan", "object": "operation", "annotation": ""}'


def objects(count: int) -> str:
    """Distinct flat triple objects, one per number."""
    return ", ".join(
        f'{{"subject": "s{n}", "predicate": "p", "object": "o"}}' for n in range(count)
    )


# A string that never loops: 0123456789101112...
DIGITS = "".join(map(str, range(1000)))


def numbered(count: int) -> str:
    """The kinds answer that labels count triples other, each numbered once."""
    return ", ".join(f'{{"n": {number}, "kind": "other"}}' for number in range(1, count + 1))


@pytest.mark.parametrize(
    ("text", "max_items"),
    [
        ('{"triples": [' + ", ".join([TRIPLE] * 3), 80),
        ('{"triples": [' + objects(81), 80),
        ('{"definitions": [{"n": 1, "definition": "' + "loops " * 334, 2),
        ('{"triples": [' + " " * 101, 80),
        ('{"answerable": true, "answer": "support enemy' + "\\u007f" * 40, None),
    ],
    ids=[
        "same object three times",
        "more objects than the cap",
        "2,001 characters unquoted",
        "101 whitespace characters",
        "issue 28 loop, 40 of its 163 repeats",
    ],
)
def test_blown_fires_on_each_sign(text: str, max_items: int | None) -> None:
    assert blown(text, max_items), f"missed {text[-80:]!r}"


@pytest.mark.parametrize(
    ("text", "max_items"),
    [
        ('{"triples": [' + ", ".join([TRIPLE] * 2) + "]}", 80),
        ('{"kinds": [' + numbered(66) + "]}", 132),
        ('{"triples": [' + objects(80) + "]}", 80),
        ('{"definitions": [{"n": 1, "definition": "' + DIGITS[:1999], 2),
        ('{"grounded": true, "reason": "' + DIGITS[:1999], None),
        ('{"answer": "' + "-" * 199, None),
    ],
    ids=[
        "same object twice",
        "66 identical labels, numbered",
        "as many objects as the cap",
        "a 1,999-character definition",
        "an uncapped one-object answer",
        "a 199-character rule",
    ],
)
def test_blown_passes_the_longest_valid_shapes(text: str, max_items: int | None) -> None:
    assert not blown(text, max_items), f"cut off {text[-80:]!r}"


@pytest.mark.parametrize(
    "text",
    [
        '{"question": "Who plans?"]',
        '{"question": "Who plans?"} {',
        '```json\n{"question": "Who plans?"}',
        '{"question": "Who \\{plans?"}',
        '{"question": "Who\nplans?"}',
    ],
    ids=["unpaired bracket", "past the end", "markdown fence", "invalid escape", "raw newline"],
)
def test_broken_fires_on_each_sign(text: str) -> None:
    assert broken(text), f"missed {text!r}"


@pytest.mark.parametrize(
    "text",
    [
        "",
        '{"answer": "a {brace} and [bracket] in \\"quotes\\" \\u2019s", "used": ["t1"]}\n',
        '{"a": [{"b": [{"c": [[], {}]}]}]}',
        '{"answer": "cut in an escape \\u20',
        '{"used": ["t1", tr',
    ],
    ids=[
        "nothing yet",
        "brackets and escapes in strings",
        "nested closings",
        "open escape",
        "open literal",
    ],
)
def test_broken_passes_valid_prefixes(text: str) -> None:
    assert not broken(text), f"cut off {text!r}"

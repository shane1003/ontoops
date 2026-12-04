import logging
import re
import zlib
from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from llm.config import LLM_FORMAT_ATTEMPTS

logger = logging.getLogger(__name__)


class RunawayOutput(OutputParserException):
    """The model kept writing past any valid answer, so the fuse blew and closed its stream."""


class MalformedJson(OutputParserException):
    """The answer broke JSON syntax mid-stream, so the fuse blew before it could fail to parse."""


STRING_BODY = r'(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*'
STRING = re.compile(f'"{STRING_BODY}"')
# One object or list cut anywhere, even inside a string or an escape.
JSON_PREFIX = re.compile(
    rf'\s*(?:[{{\[](?:"{STRING_BODY}"|[\s{{}}\[\],:.+\-\w])*(?:"{STRING_BODY}(?:\\u?[0-9a-fA-F]{{0,3}})?)?)?'
)
PAIRS = {"}": "{", "]": "["}


@dataclass(frozen=True)
class FusedCall[T: BaseModel]:
    name: str
    system: str
    user: str
    schema: type[T]
    max_tokens: int
    # Most list items a valid answer holds; None for an answer that is one object, not a list.
    max_items: int | None = None


def blown(text: str, max_items: int | None) -> bool:
    """Tells whether a partial JSON answer can no longer become a valid one.

    Args:
        text: The answer streamed so far.
        max_items: The most list items a valid answer holds; None skips that sign.

    Returns:
        True when the text writes one flat object three times, holds more flat objects than
        max_items, runs 2,000 characters without a quote, runs 100 whitespace characters, or ends in
        an open string whose last 200 characters deflate below 0.15 of their size.

    Note:
        Every list item of every schema is a flat object that carries its own text or number, so a
        valid answer never repeats one three times. No string value seen on IPB-FULL reached 2,000
        characters; the longest was a 1,387-character CQ answer. Of 13,425 recorded answers none ran
        whitespace past 31 characters, and no long string deflated below 0.315 over 200 characters;
        issue #28's loop deflates to 0.055 (2026-12-01).
    """
    repeats = 3
    longest_string = 2000
    longest_space = 100
    loop_window = 200
    loop_ratio = 0.15
    objects = Counter(re.findall(r"\{[^{}]*\}", text))
    open_string = STRING.sub("0", text).partition('"')[2]
    window = text[-loop_window:].encode()
    return (
        max(objects.values(), default=0) >= repeats
        or (max_items is not None and objects.total() > max_items)
        or (len(text) > longest_string and '"' not in text[-longest_string:])
        or re.search(rf"\s{{{longest_space + 1}}}", text) is not None
        or (
            len(open_string) >= loop_window
            and len(zlib.compress(window, wbits=-zlib.MAX_WBITS)) < loop_ratio * len(window)
        )
    )


def broken(text: str) -> bool:
    """Tells whether a partial JSON answer has already broken JSON syntax.

    Returns:
        True when the text starts with neither an object nor a list, writes an invalid escape, a
        raw control character or a stray character, closes a bracket it did not open, or writes
        past the end of its object or list.
    """
    skeleton = STRING.sub("0", text).partition('"')[0]
    opened: list[str] = []
    end = len(skeleton)
    for bracket in re.finditer(r"[{}\[\]]", skeleton):
        if bracket.group() in "{[":
            opened.append(bracket.group())
        elif not opened or opened.pop() != PAIRS[bracket.group()]:
            return True
        if not opened:
            end = bracket.end()
            break
    return not JSON_PREFIX.fullmatch(text) or bool(skeleton[end:].strip())


def _stream_answer(chat: BaseChatModel, call: FusedCall[BaseModel]) -> str:
    """Streams one JSON-mode answer and closes the stream as soon as the fuse blows.

    Raises:
        RunawayOutput: when blown() fires; its llm_output is the last 300 characters.
        MalformedJson: when broken() fires; its llm_output is the last 300 characters.
    """
    tail_chars = 300
    text = ""
    stream = chat.bind(response_format={"type": "json_object"}).stream(
        [SystemMessage(content=call.system), HumanMessage(content=call.user)],
        config={"run_name": call.name},
        max_tokens=call.max_tokens,
    )
    for chunk in stream:
        text += chunk.content if isinstance(chunk.content, str) else ""
        if broken(text) or blown(text, call.max_items):
            break
    else:
        return text
    # Closing the generator closes the HTTP stream, which ends the generation upstream.
    if isinstance(stream, Generator):
        stream.close()
    tail = text[-tail_chars:]
    if broken(text):
        logger.warning("%s broke JSON; last %d characters: %r", call.name, tail_chars, tail)
        raise MalformedJson(f"{call.name} wrote broken JSON", llm_output=tail)
    logger.warning("%s ran away; last %d characters: %r", call.name, tail_chars, tail)
    raise RunawayOutput(f"{call.name} kept writing past a valid answer", llm_output=tail)


def fused[T: BaseModel](chat: BaseChatModel, call: FusedCall[T]) -> T:
    """Asks for one JSON answer parsed into call.schema, asking again when it does not parse.

    Like a fuse, the call blows at most once and is not asked again, since temperature 0 repeats a
    runaway; broken JSON is asked again like an unparseable answer. The stage-level breaker that
    counts blown and failed calls is app's collect.

    Raises:
        RunawayOutput: when the answer runs away.
        OutputParserException: when no answer in LLM_FORMAT_ATTEMPTS attempts parses.

    Note:
        Network errors, timeouts and 5xx are left to the SDK client's own retries.
    """
    error: Exception | None = None
    for _ in range(LLM_FORMAT_ATTEMPTS):
        try:
            return call.schema.model_validate_json(_stream_answer(chat, call))
        except (ValidationError, MalformedJson) as failed:
            error = failed
    raise OutputParserException(f"{call.name} returned no parseable object") from error


def reason(error: OutputParserException) -> str:
    """Returns the exception's own message without LangChain's troubleshooting link."""
    # LangChain appends "For troubleshooting, visit: ..." on a second line.
    return str(error).splitlines()[0]

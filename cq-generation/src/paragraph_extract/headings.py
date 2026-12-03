import logging
from bisect import bisect_right
from operator import attrgetter

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from llm.fuse import FusedCall, fused
from paragraph_extract.blocks import Block
from paragraph_extract.config import (
    CANDIDATE_OVERLAP,
    LINE_TEXT_CHARS,
    MAX_DEPTH_STEP,
    PROMPTS,
    RANGE_ITEMS_FACTOR,
    RECENT_TAIL,
    WINDOW_CANDIDATES,
    WINDOW_MAX_TOKENS,
)
from paragraph_extract.errors import HeadingLLMError

logger = logging.getLogger(__name__)
HEADING_WINDOW = "heading_window"


class IdentifiedRange(BaseModel):
    begin_id: int
    end_id: int
    depth: int


class IdentifiedHeadings(BaseModel):
    headings: list[IdentifiedRange]


class Heading(BaseModel):
    begin_id: int
    end_id: int
    depth: int
    title: str


class Window(BaseModel):
    candidates: list[Block]
    shown: list[Block]
    recent: list[Heading]


def select_candidates(blocks: list[Block]) -> list[Block]:
    """Keeps the blocks the layout parser marked as headings."""
    return [block for block in blocks if block.type == "heading"]


def window_blocks(blocks: list[Block], candidates: list[Block]) -> list[Block]:
    """Adds each candidate's neighbours.

    Note:
        The parser prints labels such as "Chapter 3" as a separate paragraph next to the heading.
    """
    ids: set[int] = set()
    for candidate in candidates:
        ids.update(range(candidate.id - CANDIDATE_OVERLAP, candidate.id + CANDIDATE_OVERLAP + 1))
    return [blocks[index] for index in sorted(ids) if 0 <= index < len(blocks)]


def recent_headings(confirmed: list[Heading]) -> list[Heading]:
    """Returns the open ancestor chain plus the last confirmed headings, in reading order."""
    if not confirmed:
        return []
    chain: list[Heading] = []
    ceiling = confirmed[-1].depth + 1
    for heading in reversed(confirmed):
        if heading.depth >= ceiling:
            continue
        chain.append(heading)
        ceiling = heading.depth
        if ceiling == 0:
            break
    tail = confirmed[max(len(confirmed) - RECENT_TAIL, 0) :]
    by_begin = {heading.begin_id: heading for heading in [*chain, *tail]}
    return [by_begin[begin_id] for begin_id in sorted(by_begin)]


def window_prompt(window: Window) -> str:
    """Renders recent headings and the window lines; the mark tells which lines to judge."""
    recent = [
        f"{heading.begin_id}-{heading.end_id}\t{heading.depth}\t{heading.title[:LINE_TEXT_CHARS]}"
        for heading in window.recent
    ] or ["(none yet)"]
    candidate_ids = {candidate.id for candidate in window.candidates}
    lines: list[str] = []
    for block in window.shown:
        level = "" if block.level is None else block.level
        mark = f"h{level}" if block.id in candidate_ids else "-"
        lines.append(
            f"{block.id}\tp{block.page}\tfs={block.font_size}\tx={block.x0:.0f}\t{mark}\t"
            f"{block.text[:LINE_TEXT_CHARS]}"
        )
    return "RECENT HEADINGS\n" + "\n".join(recent) + "\n---\nCANDIDATES\n" + "\n".join(lines)


def ask_window(window: Window, chat: BaseChatModel) -> list[IdentifiedRange]:
    """Asks the LLM which ranges of one window are headings and how deep they sit.

    Raises:
        HeadingLLMError: when the answer runs away or does not parse into IdentifiedHeadings.
    """
    call = FusedCall(
        name=HEADING_WINDOW,
        system=PROMPTS.system("heading"),
        user=window_prompt(window),
        schema=IdentifiedHeadings,
        max_tokens=WINDOW_MAX_TOKENS,
        max_items=RANGE_ITEMS_FACTOR * len(window.candidates),
    )
    try:
        return fused(chat, call).headings
    except OutputParserException as error:
        raise HeadingLLMError(
            f"heading window starting at block {window.candidates[0].id} returned no parseable "
            "object"
        ) from error


def window_errors(ranges: list[IdentifiedRange], window: Window) -> list[str]:
    """Checks ranges against what the model saw.

    Returns:
        One message per bad range; empty when every range is valid.
    """
    shown_ids = {block.id for block in window.shown}
    previous_end = window.recent[-1].end_id if window.recent else None
    errors: list[str] = []
    for span in ranges:
        label = f"range {span.begin_id}-{span.end_id}"
        if span.begin_id > span.end_id:
            errors.append(f"{label} begins after it ends")
            continue
        if not all(block_id in shown_ids for block_id in range(span.begin_id, span.end_id + 1)):
            errors.append(f"{label} has ids outside the window")
            continue
        if previous_end is not None and span.begin_id <= previous_end:
            errors.append(f"{label} does not come after block {previous_end}")
        previous_end = span.end_id
    return errors


def clamp_depth(span: IdentifiedRange, depth_limit: int) -> int:
    """Cuts a depth to 0..depth_limit; a wrong depth spoils one heading, not the document."""
    depth = min(max(span.depth, 0), depth_limit)
    if depth != span.depth:
        logger.warning(
            "heading %d-%d depth %d clamped to %d", span.begin_id, span.end_id, span.depth, depth
        )
    return depth


def identify_headings(blocks: list[Block], chat: BaseChatModel) -> list[Heading]:
    """Slides a window over the heading candidates and confirms headings.

    Returns:
        The confirmed headings, or none at all when any window's ranges are invalid.
    """
    candidates = select_candidates(blocks)
    confirmed: list[Heading] = []
    start = 0
    while start < len(candidates):
        judged = candidates[start : start + WINDOW_CANDIDATES]
        window = Window(
            candidates=judged,
            shown=window_blocks(blocks, judged),
            recent=recent_headings(confirmed),
        )
        ranges = ask_window(window, chat)
        errors = window_errors(ranges, window)
        if errors:
            logger.warning("heading window rejected, continuing without headings: %s", errors)
            return []
        depth_limit = confirmed[-1].depth + MAX_DEPTH_STEP if confirmed else 0
        for span in ranges:
            depth = clamp_depth(span, depth_limit)
            title = " ".join(block.text for block in blocks[span.begin_id : span.end_id + 1])
            confirmed.append(
                Heading(begin_id=span.begin_id, end_id=span.end_id, depth=depth, title=title)
            )
            depth_limit = depth + MAX_DEPTH_STEP
        start += WINDOW_CANDIDATES
        if confirmed:
            start = max(start, bisect_right(candidates, confirmed[-1].end_id, key=attrgetter("id")))
    return confirmed

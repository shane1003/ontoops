import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, pairwise, repeat

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from paragraph_extract.blocks import Block
from paragraph_extract.config import (
    BULLET_INDENT,
    BULLET_MARK,
    BULLET_START,
    INDENT_TOLERANCE_PT,
    MARGIN_LINE_CHARS,
    PARAGRAPH_EXTRACT_CONCURRENCY,
    PRIVATE_USE_BULLET,
    PROMPTS,
    WINDOW_BLOCKS,
    WINDOW_MAX_TOKENS,
)
from paragraph_extract.sections import SectionedBlock

logger = logging.getLogger(__name__)


class Paragraph(BaseModel):
    seq: int
    heading_path: list[str]
    pages: list[int]
    text: str


class Section(BaseModel):
    heading_path: list[str]
    blocks: list[Block]


class BlockWindow(BaseModel):
    heading_path: list[str]
    carried: list[Block]
    chunk: list[Block]

    @property
    def shown(self) -> list[Block]:
        return [*self.carried, *self.chunk]


class GroupedBlocks(BaseModel):
    paragraphs: list[list[int]]
    skipped: list[int]


def section_runs(sectioned: list[SectionedBlock]) -> list[Section]:
    """Groups consecutive blocks that share a heading path."""
    sections: list[Section] = []
    for item in sectioned:
        if sections and sections[-1].heading_path == item.heading_path:
            sections[-1].blocks.append(item.block)
            continue
        sections.append(Section(heading_path=item.heading_path, blocks=[item.block]))
    return sections


def window_prompt(window: BlockWindow) -> str:
    """Lists the section path and one tab-separated row per shown block.

    Note:
        Rows keep the extracted text, private-use bullets included.
    """
    path_lines = window.heading_path or ["(none)"]
    rows = [
        f"{block.id}\tp{block.page}\tx0={block.x0:.0f}\tx1={block.x1:.0f}\tfs={block.font_size}\t"
        f"{block.text.replace('\n', ' ')}"
        for block in window.shown
    ]
    return "SECTION\n" + "\n".join(path_lines) + "\n\nBLOCKS\n" + "\n".join(rows)


def ask_window(window: BlockWindow, chat: BaseChatModel) -> str:
    """Asks the LLM to continue a JSON answer whose first paragraph is the carried one.

    Returns:
        The prefilled prefix plus the model's continuation, not yet validated.
    """
    prefix = '{"paragraphs": [[' + ", ".join(str(block.id) for block in window.carried)
    result = chat.invoke(
        [
            SystemMessage(content=PROMPTS.system("paragraph")),
            HumanMessage(content=window_prompt(window)),
            AIMessage(content=prefix),
        ],
        config={"run_name": "paragraph_window"},
        max_tokens=WINDOW_MAX_TOKENS,
        # vLLM continues the last assistant message instead of opening a new turn.
        extra_body={"continue_final_message": True, "add_generation_prompt": False},
    )
    completion = result.content if isinstance(result.content, str) else ""
    return prefix + completion


def window_errors(grouped: GroupedBlocks, window: BlockWindow) -> list[str]:
    """Checks that every shown id appears exactly once, in reading order.

    Returns:
        One message per kind of violation; empty when the grouping is valid.
    """
    shown_ids = {block.id for block in window.shown}
    flat = list(chain.from_iterable(grouped.paragraphs))
    counts = Counter([*flat, *grouped.skipped])
    errors: list[str] = []
    if any(not ids for ids in grouped.paragraphs):
        errors.append("empty paragraph")
    missing = sorted(shown_ids - counts.keys())
    if missing:
        errors.append(f"ids missing: {missing}")
    unknown = sorted(counts.keys() - shown_ids)
    if unknown:
        errors.append(f"ids not shown: {unknown}")
    repeated = sorted(block_id for block_id, count in counts.items() if count > 1)
    if repeated:
        errors.append(f"ids repeated: {repeated}")
    if any(later <= earlier for earlier, later in pairwise(flat)):
        errors.append("ids in paragraphs do not ascend")
    return errors


def fallback_groups(window: BlockWindow, errors: list[str]) -> list[list[Block]]:
    """Keeps the carried paragraph and makes every new block its own paragraph."""
    shown = window.shown
    logger.warning(
        "paragraph window %d-%d rejected, new blocks kept one per paragraph: %s",
        shown[0].id,
        shown[-1].id,
        errors,
    )
    singles = [[block] for block in window.chunk]
    if window.carried:
        return [window.carried, *singles]
    return singles


def group_window(window: BlockWindow, chat: BaseChatModel) -> list[list[Block]]:
    """Groups the blocks of one window into paragraphs, dropping skipped blocks.

    Returns:
        The groups, or the carried group and one group per new block on an invalid answer.
    """
    answer = ask_window(window, chat)
    try:
        grouped = GroupedBlocks.model_validate_json(answer)
    except ValidationError:
        return fallback_groups(window, ["unparseable answer"])
    errors = window_errors(grouped, window)
    if errors:
        return fallback_groups(window, errors)
    by_id = {block.id: block for block in window.shown}
    groups: list[list[Block]] = []
    for ids in grouped.paragraphs:
        groups.append([by_id[block_id] for block_id in ids])
    return groups


def group_section(section: Section, chat: BaseChatModel) -> list[list[Block]]:
    """Groups a section window by window, carrying each window's last paragraph forward."""
    if len(section.blocks) == 1:
        return [section.blocks]
    groups: list[list[Block]] = []
    carried: list[Block] = []
    for start in range(0, len(section.blocks), WINDOW_BLOCKS):
        window = BlockWindow(
            heading_path=section.heading_path,
            carried=carried,
            chunk=section.blocks[start : start + WINDOW_BLOCKS],
        )
        window_groups = group_window(window, chat)
        groups.extend(window_groups[:-1])
        carried = window_groups[-1]
    groups.append(carried)
    return groups


def page_margins(blocks: list[Block]) -> dict[int, float]:
    """Finds each page's left text margin from its long blocks.

    Returns:
        The leftmost x0 by page number; a page without a long block has no entry.
    """
    margins: dict[int, float] = {}
    for block in blocks:
        if len(block.text) <= MARGIN_LINE_CHARS:
            continue
        margins[block.page] = min(margins.get(block.page, block.x0), block.x0)
    return margins


def push_bullet(stack: list[float], x0: float) -> list[float]:
    """Computes the open bullet levels after a bullet at x0.

    Returns:
        A new list of the open levels, deepest last.
    """
    levels = list(stack)
    while levels and x0 < levels[-1] - INDENT_TOLERANCE_PT:
        levels.pop()
    if not levels or x0 > levels[-1] + INDENT_TOLERANCE_PT:
        levels.append(x0)
    return levels


def paragraph_lines(blocks: list[Block], margins: dict[int, float]) -> list[list[str]]:
    """Groups blocks into lines; bullets open indented lines, a block left of a list closes it."""
    lines: list[list[str]] = []
    stack: list[float] = []
    for block in blocks:
        x0 = block.x0 - margins.get(block.page, block.x0)
        piece = PRIVATE_USE_BULLET.sub(BULLET_MARK, block.text)
        if BULLET_START.match(block.text):
            stack = push_bullet(stack, x0)
            lines.append([BULLET_INDENT * len(stack) + piece])
        elif not lines or (stack and x0 < stack[-1] - INDENT_TOLERANCE_PT):
            stack = []
            lines.append([piece])
        else:
            lines[-1].append(piece)
    return lines


def join_pieces(pieces: list[str]) -> str:
    """Joins one line's pieces; Hangul breaks mid-word, so only ASCII neighbours get a space."""
    text = pieces[0]
    for piece in pieces[1:]:
        text += (" " if text[-1].isascii() or piece[0].isascii() else "") + piece
    return text


def paragraph_text(blocks: list[Block], margins: dict[int, float]) -> str:
    """Joins block texts; bullets start new lines indented one BULLET_INDENT per depth."""
    return "\n".join(join_pieces(line) for line in paragraph_lines(blocks, margins))


def merge_paragraphs(  # noqa: PLR0913, PLR0917 margins are document-wide, measured before sectioning
    sectioned: list[SectionedBlock], chat: BaseChatModel, margins: dict[int, float]
) -> list[Paragraph]:
    """Groups every section into paragraphs, sections concurrently, in reading order."""
    sections = section_runs(sectioned)
    with ThreadPoolExecutor(max_workers=PARAGRAPH_EXTRACT_CONCURRENCY) as pool:
        grouped = list(pool.map(group_section, sections, repeat(chat)))
    paragraphs: list[Paragraph] = []
    for section, groups in zip(sections, grouped, strict=True):
        for blocks in groups:
            paragraphs.append(
                Paragraph(
                    seq=len(paragraphs),
                    heading_path=section.heading_path,
                    pages=list(dict.fromkeys(block.page for block in blocks)),
                    text=paragraph_text(blocks, margins),
                )
            )
    return paragraphs

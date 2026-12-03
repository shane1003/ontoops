import json
import logging
from operator import attrgetter
from typing import Any

import pytest
from fake_chat import fake_chat
from langchain_core.exceptions import ModelConnectionError
from odl_factory import LEFT_EDGE, blocks_of, id_of, indented_node, odl_node
from pydantic import ValidationError

from paragraph_extract import paragraphs
from paragraph_extract.blocks import Block
from paragraph_extract.config import (
    MARGIN_LINE_CHARS,
    PARAGRAPH_FORMAT_PATH,
    PARAGRAPH_INSTRUCTIONS_PATH,
    PROMPTS,
)
from paragraph_extract.paragraphs import (
    BlockWindow,
    GroupedBlocks,
    Paragraph,
    ask_window,
    group_window,
    join_pieces,
    merge_paragraphs,
    page_margins,
    paragraph_lines,
    paragraph_text,
    section_runs,
    window_errors,
    window_prompt,
)
from paragraph_extract.sections import SectionedBlock

NEXT_PAGE = 2
SECTION = ["Chapter 1 Overview"]
SUBSECTION = ["Chapter 1 Overview", "Scope"]
OTHER_SECTION = ["Chapter 2 Threat"]
PAIR = 2
OPENING = '{"paragraphs": [['
CONTINUE_FINAL_MESSAGE = {"continue_final_message": True, "add_generation_prompt": False}
PUA_BULLET = ""
NO_MARGINS: dict[int, float] = {}
LONG_LINE = "The force conducts operations in depth across the whole area."
INDENT_STEP = 18.0  # depth 사이 간격(측정값)
JITTER = 2.0  # 같은 depth 의 x0 흔들림 상한(측정값)
WRAP_OFFSET = 8.0  # wrapped line 이 bullet 기호 뒤 글자에 맞춰 들어간 거리
OTHER_MARGIN = 90.0  # 맞은쪽 page 의 margin
BULLET_OFFSET = 25.0  # margin 에서 들여 쓴 bullet 위치. INDENT_TOLERANCE_PT 보다 크기만 하면 된다
BODY = ("The force conducts", "operations in depth.", "Page 12", "Next passage.")


def body_blocks() -> list[Block]:
    return blocks_of(*(odl_node(text) for text in BODY))


def ids(blocks: list[Block], *texts: str) -> list[int]:
    return [id_of(blocks, text) for text in texts]


def in_section(blocks: list[Block], path: list[str]) -> list[SectionedBlock]:
    return [SectionedBlock(block=b, heading_path=path) for b in blocks]


def window_of(blocks: list[Block], carried_count: int) -> BlockWindow:
    return BlockWindow(
        heading_path=SECTION, carried=blocks[:carried_count], chunk=blocks[carried_count:]
    )


def row(block: Block) -> str:
    return (
        f"{block.id}\tp{block.page}\tx0={block.x0:.0f}\tx1={block.x1:.0f}"
        f"\tfs={block.font_size}\t{block.text}"
    )


def continuing(prefix: str, paragraph_ids: list[list[int]], skipped: list[int]) -> str:
    whole = json.dumps({"paragraphs": paragraph_ids, "skipped": skipped})
    assert whole.startswith(prefix), f"{whole} does not continue {prefix}"
    return whole.removeprefix(prefix)


def grouped(paragraph_ids: list[list[int]], skipped: list[int]) -> GroupedBlocks:
    return GroupedBlocks(paragraphs=paragraph_ids, skipped=skipped)


def texts(result: list[Paragraph]) -> list[str]:
    return [p.text for p in result]


def indented_text(*nodes: dict[str, Any]) -> str:
    blocks = blocks_of(*nodes)
    return paragraph_text(blocks, page_margins(blocks))


BODY_IDS = ids(body_blocks(), *BODY)


def test_section_runs_split_where_the_heading_path_changes() -> None:
    bs = body_blocks()

    result = section_runs(in_section(bs[:PAIR], SECTION) + in_section(bs[PAIR:], OTHER_SECTION))

    paths = [s.heading_path for s in result]
    assert paths == [SECTION, OTHER_SECTION], f"got {paths}"
    block_texts = [[b.text for b in s.blocks] for s in result]
    assert block_texts == [
        ["The force conducts", "operations in depth."],
        ["Page 12", "Next passage."],
    ], f"got {block_texts}"


def test_section_runs_start_a_new_section_when_a_path_returns() -> None:
    bs = body_blocks()

    result = section_runs(
        in_section([bs[0]], SECTION)
        + in_section([bs[1]], OTHER_SECTION)
        + in_section([bs[PAIR]], SECTION)
    )

    paths = [s.heading_path for s in result]
    assert paths == [SECTION, OTHER_SECTION, SECTION], f"got {paths}"


def test_single_block_section_gives_one_paragraph_without_a_call() -> None:
    chat = fake_chat()

    result = merge_paragraphs(
        in_section(blocks_of(odl_node("홀로 선 문단.")), SECTION), chat, NO_MARGINS
    )

    expected = [Paragraph(seq=0, heading_path=SECTION, pages=[1], text="홀로 선 문단.")]
    assert result == expected, f"got {result}"
    assert chat.received == [], f"LLM was called: {chat.received}"


def test_each_section_is_asked_in_its_own_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paragraphs, "PARAGRAPH_EXTRACT_CONCURRENCY", 1)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(OPENING, [[a, b]], []), continuing(OPENING, [[c, d]], []))

    result = merge_paragraphs(
        in_section(bs[:PAIR], SECTION) + in_section(bs[PAIR:], OTHER_SECTION), chat, NO_MARGINS
    )

    assert chat.responses == [], f"unused responses: {chat.responses}"
    first = f"SECTION\nChapter 1 Overview\n\nBLOCKS\n{row(bs[0])}\n{row(bs[1])}"
    assert chat.human_prompt(0) == first, f"got {chat.human_prompt(0)}"
    second = "SECTION\nChapter 2 Threat\n\nBLOCKS\n"
    assert chat.human_prompt(1).startswith(second), f"got {chat.human_prompt(1)}"
    assert texts(result) == ["The force conducts operations in depth.", "Page 12 Next passage."], (
        f"got {texts(result)}"
    )


def test_block_window_shows_carried_blocks_before_the_chunk() -> None:
    blocks = body_blocks()

    shown = window_of(blocks, PAIR).shown

    assert shown == blocks, f"got {[block.text for block in shown]}"


def test_window_prompt_lists_the_heading_path_and_block_rows() -> None:
    bs = body_blocks()

    result = window_prompt(window_of(bs, 0).model_copy(update={"heading_path": SUBSECTION}))

    expected = "SECTION\nChapter 1 Overview\nScope\n\nBLOCKS\n" + "\n".join(row(b) for b in bs)
    assert result == expected, f"got {result}"


def test_window_prompt_says_none_without_a_heading_path() -> None:
    result = window_prompt(window_of(body_blocks(), 0).model_copy(update={"heading_path": []}))

    assert result.startswith("SECTION\n(none)\n\nBLOCKS\n"), f"got {result}"


def test_window_prompt_puts_each_block_on_one_line() -> None:
    result = window_prompt(window_of(blocks_of(odl_node("first line\nsecond line")), 0))

    last_line = result.splitlines()[-1]
    assert last_line.endswith("\tfirst line second line"), f"got {last_line}"


def test_window_prompt_keeps_private_use_bullets() -> None:
    result = window_prompt(window_of(blocks_of(odl_node(f"{PUA_BULLET} 첫 항목")), 0))

    last_line = result.splitlines()[-1]
    assert last_line.endswith(f"\t{PUA_BULLET} 첫 항목"), f"got {last_line!r}"


def test_window_prompt_lists_carried_rows_before_the_chunk() -> None:
    bs = body_blocks()

    result = window_prompt(window_of(bs, PAIR))

    rows = result.split("BLOCKS\n")[1].splitlines()
    assert rows == [row(b) for b in bs], f"got {rows}"


def test_ask_window_sends_system_human_and_an_open_prefill() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    window = window_of(bs, 0)
    completion = continuing(OPENING, [[a, b, c, d]], [])
    chat = fake_chat(completion)

    result = ask_window(window, chat)

    assert result == OPENING + completion, f"got {result}"
    expected_system = PROMPTS.system("paragraph")
    assert chat.system_prompt(0) == expected_system, "system prompt differs"
    assert chat.human_prompt(0) == window_prompt(window), "human prompt differs"
    assert chat.assistant_prefix(0) == OPENING, f"got {chat.assistant_prefix(0)}"
    assert chat.call_options[0]["extra_body"] == CONTINUE_FINAL_MESSAGE, (
        f"got {chat.call_options[0]}"
    )
    expected_max_tokens = 2000
    assert chat.call_options[0]["max_tokens"] == expected_max_tokens, f"got {chat.call_options[0]}"


def test_ask_window_prefills_the_carried_ids() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(f"{OPENING}{a}, {b}", [[a, b], [c, d]], []))

    ask_window(window_of(bs, PAIR), chat)

    assert chat.assistant_prefix(0) == f"{OPENING}{a}, {b}", f"got {chat.assistant_prefix(0)}"


def test_ask_window_lets_model_errors_propagate() -> None:
    cause = ModelConnectionError("unreachable")
    chat = fake_chat(cause)

    with pytest.raises(ModelConnectionError) as excinfo:
        ask_window(window_of(body_blocks(), 0), chat)

    assert excinfo.value is cause, f"got {excinfo.value!r}"


def test_window_errors_accepts_every_shown_id_once() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b], [d]], [c]), window_of(bs, 0))

    assert result == [], f"got {result}"


def test_window_errors_counts_carried_ids_as_shown() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b], [c, d]], []), window_of(bs, 1))

    assert result == [], f"got {result}"


def test_window_errors_rejects_an_empty_paragraph() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b], [], [c, d]], []), window_of(bs, 0))

    assert "empty paragraph" in result, f"got {result}"


def test_window_errors_rejects_a_missing_id() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[b, c, d]], []), window_of(bs, 1))

    assert f"ids missing: {[a]}" in result, f"got {result}"


def test_window_errors_rejects_an_id_that_was_not_shown() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b, c, d, len(bs)]], []), window_of(bs, 0))

    assert f"ids not shown: {[len(bs)]}" in result, f"got {result}"


def test_window_errors_rejects_an_id_in_two_paragraphs() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b], [b, c, d]], []), window_of(bs, 0))

    assert f"ids repeated: {[b]}" in result, f"got {result}"


def test_window_errors_rejects_an_id_both_grouped_and_skipped() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, b, c, d]], [c]), window_of(bs, 0))

    assert f"ids repeated: {[c]}" in result, f"got {result}"


def test_window_errors_rejects_ids_out_of_reading_order() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = window_errors(grouped([[a, c], [b, d]], []), window_of(bs, 0))

    assert "ids in paragraphs do not ascend" in result, f"got {result}"


def test_group_window_builds_groups_and_drops_skipped_blocks() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(OPENING, [[a, b], [d]], [c]))

    result = group_window(window_of(bs, 0), chat)

    block_ids = [list(map(attrgetter("id"), group)) for group in result]
    assert block_ids == [[a, b], [d]], f"got {block_ids}"


def test_group_window_rebuilds_the_carried_paragraph_from_the_answer() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(f"{OPENING}{a}, {b}", [[a, b, c], [d]], []))

    result = group_window(window_of(bs, PAIR), chat)

    block_ids = [list(map(attrgetter("id"), group)) for group in result]
    assert block_ids == [[a, b, c], [d]], f"got {block_ids}"


@pytest.mark.parametrize(
    "completion",
    [
        continuing(OPENING, [BODY_IDS], []) + "}",
        continuing(OPENING, [BODY_IDS], []) + "\n```",
        continuing(OPENING, [BODY_IDS], []) + json.dumps({"paragraphs": [BODY_IDS], "skipped": []}),
        ", ".join(str(block_id) for block_id in BODY_IDS) + "]]}",
        "none of these are paragraphs",
    ],
)
def test_unparseable_answer_rejects_the_window(
    completion: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)

    result = group_window(window_of(bs, 0), fake_chat(completion))

    block_ids = [list(map(attrgetter("id"), group)) for group in result]
    assert block_ids == [[a], [b], [c], [d]], f"got {block_ids}"
    assert "unparseable answer" in caplog.text, f"got {caplog.text}"


def test_invalid_answer_splits_the_window_into_single_blocks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(OPENING, [[a, b, c]], []))

    result = group_window(window_of(bs, 0), chat)

    block_ids = [list(map(attrgetter("id"), group)) for group in result]
    assert block_ids == [[a], [b], [c], [d]], f"got {block_ids}"
    assert "rejected" in caplog.text, f"got {caplog.text}"
    assert f"ids missing: {[d]}" in caplog.text, f"got {caplog.text}"


def test_rejected_window_keeps_the_carried_paragraph(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(f"{OPENING}{a}, {b}", [[a, b, c, d, len(bs)]], []))

    result = group_window(window_of(bs, PAIR), chat)

    block_ids = [list(map(attrgetter("id"), group)) for group in result]
    assert block_ids == [[a, b], [c], [d]], f"got {block_ids}"
    assert "ids not shown" in caplog.text, f"got {caplog.text}"


def test_carried_paragraph_is_shown_again_and_prefilled_in_the_next_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(paragraphs, "WINDOW_BLOCKS", PAIR)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(
        continuing(OPENING, [[a], [b]], []), continuing(f"{OPENING}{b}", [[b, c], [d]], [])
    )

    result = merge_paragraphs(in_section(bs, SECTION), chat, NO_MARGINS)

    assert chat.responses == [], f"unused responses: {chat.responses}"
    shown_again = "BLOCKS\n" + "\n".join(row(x) for x in bs[1:])
    assert chat.human_prompt(1).endswith(shown_again), f"got {chat.human_prompt(1)}"
    assert chat.assistant_prefix(1) == f"{OPENING}{b}", f"got {chat.assistant_prefix(1)}"
    assert texts(result) == [
        "The force conducts",
        "operations in depth. Page 12",
        "Next passage.",
    ], f"got {texts(result)}"


def test_carried_paragraph_runs_across_windows_until_the_section_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(paragraphs, "WINDOW_BLOCKS", PAIR)
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(
        continuing(OPENING, [[a, b]], []), continuing(f"{OPENING}{a}, {b}", [[a, b, c, d]], [])
    )

    result = merge_paragraphs(in_section(bs, SECTION), chat, NO_MARGINS)

    assert texts(result) == [" ".join(BODY)], f"got {texts(result)}"
    shown_rows = chat.human_prompt(1).split("BLOCKS\n")[1].splitlines()
    assert len(shown_rows) == len(bs), f"got {shown_rows}"


def test_rejected_window_carries_its_last_single_block_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(paragraphs, "WINDOW_BLOCKS", PAIR)
    five = blocks_of(*(odl_node(t) for t in (*BODY, "Closing line.")))
    _, b, c, d = ids(five, *BODY)
    e = id_of(five, "Closing line.")
    chat = fake_chat(
        "not json",
        continuing(f"{OPENING}{b}", [[b, c, d]], []),
        continuing(f"{OPENING}{b}, {c}, {d}", [[b, c, d], [e]], []),
    )

    result = merge_paragraphs(in_section(five, SECTION), chat, NO_MARGINS)

    assert chat.responses == [], f"unused responses: {chat.responses}"
    assert chat.assistant_prefix(1) == f"{OPENING}{b}", f"got {chat.assistant_prefix(1)}"
    assert chat.assistant_prefix(2) == f"{OPENING}{b}, {c}, {d}", f"got {chat.assistant_prefix(2)}"
    assert texts(result) == [
        "The force conducts",
        "operations in depth. Page 12 Next passage.",
        "Closing line.",
    ], f"got {texts(result)}"


def test_merge_paragraphs_drops_skipped_blocks_and_keeps_the_path() -> None:
    bs = body_blocks()
    a, b, c, d = ids(bs, *BODY)
    chat = fake_chat(continuing(OPENING, [[a, b], [d]], [c]))

    result = merge_paragraphs(in_section(bs, SUBSECTION), chat, NO_MARGINS)

    expected = [
        Paragraph(
            seq=0,
            heading_path=SUBSECTION,
            pages=[1],
            text="The force conducts operations in depth.",
        ),
        Paragraph(seq=1, heading_path=SUBSECTION, pages=[1], text="Next passage."),
    ]
    assert result == expected, f"got {result}"


def test_pages_accumulate_in_reading_order_without_duplicates() -> None:
    blocks = blocks_of(
        odl_node("첫 조각"),
        odl_node("둘째 조각", page=NEXT_PAGE),
        odl_node("셋째 조각.", page=NEXT_PAGE),
    )
    chat = fake_chat(continuing(OPENING, [ids(blocks, "첫 조각", "둘째 조각", "셋째 조각.")], []))

    result = merge_paragraphs(in_section(blocks, SECTION), chat, NO_MARGINS)

    assert len(result) == 1, f"got {result}"
    assert result[0].pages == [1, NEXT_PAGE], f"got {result[0].pages}"


def test_paragraph_text_puts_each_bullet_on_its_own_line() -> None:
    blocks = blocks_of(
        odl_node("Units report:"),
        odl_node("• position"),
        odl_node("- strength"),
        odl_node("▪ supply"),
    )

    result = paragraph_text(blocks, page_margins(blocks))

    assert result == "Units report:\n  • position\n  - strength\n  ▪ supply", f"got {result!r}"


def test_paragraph_text_replaces_a_private_use_bullet() -> None:
    blocks = blocks_of(odl_node("부대는 다음을 보고한다:"), odl_node(f"{PUA_BULLET} 위치"))

    result = paragraph_text(blocks, page_margins(blocks))

    assert result == "부대는 다음을 보고한다:\n  • 위치", f"got {result!r}"
    assert PUA_BULLET not in result, f"got {result!r}"


def test_paragraph_text_replaces_a_private_use_bullet_that_opens_the_paragraph() -> None:
    blocks = blocks_of(odl_node(f"{PUA_BULLET} 홀로 남은 항목"))

    result = paragraph_text(blocks, page_margins(blocks))

    assert result == "  • 홀로 남은 항목", f"got {result!r}"


def test_paragraph_text_joins_hangul_fragments_without_space() -> None:
    blocks = blocks_of(
        odl_node("(1) 군세군은 민간인 대피, 의료, 재정 지"), odl_node("원을 수행 중.")
    )

    result = paragraph_text(blocks, page_margins(blocks))

    assert result == "(1) 군세군은 민간인 대피, 의료, 재정 지원을 수행 중.", f"got {result!r}"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("The North Korean", "People's Army", "The North Korean People's Army"),
        ("작전 단계", "Phase II 진입", "작전 단계 Phase II 진입"),
        ("Phase II", "진입", "Phase II 진입"),
    ],
)
def test_paragraph_text_joins_ascii_neighbours_with_a_space(
    first: str, second: str, expected: str
) -> None:
    blocks = blocks_of(odl_node(first), odl_node(second))

    result = paragraph_text(blocks, page_margins(blocks))

    assert result == expected, f"got {result!r}"


def test_page_margins_take_the_leftmost_long_block_of_each_page() -> None:
    blocks = blocks_of(
        indented_node(LONG_LINE, LEFT_EDGE + INDENT_STEP),
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("a" * MARGIN_LINE_CHARS, LEFT_EDGE - INDENT_STEP),
        indented_node(LONG_LINE, OTHER_MARGIN, page=NEXT_PAGE),
    )

    result = page_margins(blocks)

    assert result == {1: LEFT_EDGE, NEXT_PAGE: OTHER_MARGIN}, f"got {result}"


def test_page_margins_leave_out_a_page_without_long_blocks() -> None:
    blocks = blocks_of(odl_node("• a"), indented_node(LONG_LINE, LEFT_EDGE, page=NEXT_PAGE))

    result = page_margins(blocks)

    assert result == {NEXT_PAGE: LEFT_EDGE}, f"got {result}"


def test_paragraph_text_puts_bullets_at_the_same_x0_at_the_same_depth() -> None:
    result = indented_text(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• a", LEFT_EDGE),
        indented_node("• b", LEFT_EDGE),
    )

    assert result == f"{LONG_LINE}\n  • a\n  • b", f"got {result!r}"


def test_paragraph_text_indents_a_deeper_bullet_and_returns_to_the_shallower_depth() -> None:
    result = indented_text(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• a", LEFT_EDGE),
        indented_node("- b", LEFT_EDGE + INDENT_STEP),
        indented_node("• c", LEFT_EDGE),
    )

    assert result == f"{LONG_LINE}\n  • a\n    - b\n  • c", f"got {result!r}"


def test_paragraph_text_absorbs_jitter_at_the_same_depth() -> None:
    result = indented_text(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• a", LEFT_EDGE),
        indented_node("• b", LEFT_EDGE + JITTER),
        indented_node("• c", LEFT_EDGE - JITTER),
    )

    assert result == f"{LONG_LINE}\n  • a\n  • b\n  • c", f"got {result!r}"


@pytest.mark.parametrize(
    ("offset", "first", "second", "expected"),
    [
        (0.0, "• Units report their", "position daily.", "  • Units report their position daily."),
        (
            WRAP_OFFSET,
            "• Units report their",
            "position daily.",
            "  • Units report their position daily.",
        ),
        (WRAP_OFFSET, "• 부대는 위치를 보", "고한다.", "  • 부대는 위치를 보고한다."),
    ],
)
def test_paragraph_text_appends_a_wrapped_line_to_its_bullet(
    offset: float, first: str, second: str, expected: str
) -> None:
    result = indented_text(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node(first, LEFT_EDGE),
        indented_node(second, LEFT_EDGE + offset),
    )

    assert result == f"{LONG_LINE}\n{expected}", f"got {result!r}"


def test_paragraph_text_starts_a_depth_zero_line_left_of_the_open_bullet() -> None:
    result = indented_text(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• a", LEFT_EDGE + INDENT_STEP),
        indented_node("Next sentence", LEFT_EDGE),
        indented_node("continues.", LEFT_EDGE),
    )

    assert result == f"{LONG_LINE}\n  • a\nNext sentence continues.", f"got {result!r}"


def test_paragraph_text_measures_depth_from_each_page_margin() -> None:
    margins = page_margins(
        blocks_of(
            indented_node(LONG_LINE, LEFT_EDGE),
            indented_node(LONG_LINE, OTHER_MARGIN, page=NEXT_PAGE),
        )
    )
    bullets = blocks_of(
        indented_node("• a", LEFT_EDGE + BULLET_OFFSET),
        indented_node("• b", OTHER_MARGIN + BULLET_OFFSET, page=NEXT_PAGE),
    )

    result = paragraph_text(bullets, margins)

    assert result == "  • a\n  • b", f"got {result!r}"


def test_paragraph_text_uses_relative_zero_on_a_page_without_long_blocks() -> None:
    bullets = blocks_of(
        indented_node("• a", LEFT_EDGE + BULLET_OFFSET),
        indented_node("• b", LEFT_EDGE + BULLET_OFFSET + INDENT_STEP),
    )
    margins = page_margins(bullets)

    result = paragraph_text(bullets, margins)

    assert margins == {}, f"got {margins}"
    assert result == "  • a\n  • b", f"got {result!r}"


def test_paragraph_lines_keep_a_wrapped_line_as_a_piece_of_its_bullet_line() -> None:
    blocks = blocks_of(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• Units report their", LEFT_EDGE),
        indented_node("position daily.", LEFT_EDGE + WRAP_OFFSET),
    )

    result = paragraph_lines(blocks, page_margins(blocks))

    expected = [[LONG_LINE], ["  • Units report their", "position daily."]]
    assert result == expected, f"got {result}"


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["Phase II", "진입"], "Phase II 진입"),
        (["작전 단계", "Phase II 진입"], "작전 단계 Phase II 진입"),
    ],
)
def test_join_pieces_puts_a_space_only_next_to_ascii(pieces: list[str], expected: str) -> None:
    result = join_pieces(pieces)

    assert result == expected, f"got {result!r}"


def test_seq_is_assigned_in_reading_order_from_zero() -> None:
    bs = body_blocks()
    chat = fake_chat()

    result = merge_paragraphs(
        in_section([bs[0]], SECTION)
        + in_section([bs[1]], OTHER_SECTION)
        + in_section([bs[PAIR]], SUBSECTION),
        chat,
        NO_MARGINS,
    )

    seqs = [p.seq for p in result]
    assert seqs == list(range(len(result))), f"got {seqs}"
    assert texts(result) == list(BODY[:-1]), f"got {texts(result)}"
    assert chat.received == [], f"LLM was called: {chat.received}"


def test_empty_input_gives_no_paragraphs() -> None:
    result = merge_paragraphs([], fake_chat(), NO_MARGINS)

    assert result == [], f"got {result}"


def test_merge_paragraphs_raises_when_the_llm_fails() -> None:
    chat = fake_chat(ModelConnectionError("unreachable"))

    with pytest.raises(ModelConnectionError):
        merge_paragraphs(in_section(body_blocks(), SECTION), chat, NO_MARGINS)


@pytest.mark.parametrize(
    "answer",
    ["{}", '{"paragraphs": [[0]]}', '{"groups": [[0]], "skipped": []}'],
)
def test_grouped_blocks_rejects_key_drift(answer: str) -> None:
    with pytest.raises(ValidationError):
        GroupedBlocks.model_validate_json(answer)


def test_paragraph_format_names_every_response_field() -> None:
    text = PARAGRAPH_FORMAT_PATH.read_text(encoding="utf-8")

    for name in GroupedBlocks.model_fields:
        assert name in text, f"{name} is not named in the format file"


def test_paragraph_instructions_leave_json_to_the_format_file() -> None:
    text = PARAGRAPH_INSTRUCTIONS_PATH.read_text(encoding="utf-8")

    assert "JSON" not in text, "instructions mention JSON"

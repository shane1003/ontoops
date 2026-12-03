import logging
from typing import Any

import pytest
from fake_chat import fake_chat
from langchain_core.exceptions import OutputParserException
from odl_factory import blocks_of, heading_node, id_of, large_font_node, odl_node, texts_of
from pydantic import ValidationError

from paragraph_extract import headings
from paragraph_extract.blocks import Block
from paragraph_extract.config import (
    HEADING_FORMAT_PATH,
    HEADING_INSTRUCTIONS_PATH,
    LINE_TEXT_CHARS,
    PROMPTS,
)
from paragraph_extract.errors import HeadingLLMError
from paragraph_extract.headings import (
    Heading,
    IdentifiedHeadings,
    IdentifiedRange,
    Window,
    ask_window,
    clamp_depth,
    identify_headings,
    recent_headings,
    select_candidates,
    window_blocks,
    window_errors,
    window_prompt,
)

CHILD_DEPTH = 1
GRANDCHILD_DEPTH = 2
PAIR = 2


def outline_blocks() -> list[Block]:
    return blocks_of(
        odl_node("Cover note."),
        odl_node("Chapter 1"),
        heading_node("Overview"),
        odl_node("Overview body."),
        heading_node("Scope"),
        odl_node("Scope body."),
        heading_node("Limits"),
        odl_node("Limits body."),
        odl_node("More body."),
        odl_node("Even more body."),
        heading_node("Chapter 2 Threat"),
        odl_node("Threat body."),
    )


def window_of(blocks: list[Block], texts: tuple[str, ...]) -> Window:
    judged = [block for block in blocks if block.text in texts]
    return Window(candidates=judged, shown=window_blocks(blocks, judged), recent=[])


def candidate_line(block: Block) -> str:
    return (
        f"{block.id}\tp{block.page}\tfs={block.font_size}\tx={block.x0:.0f}"
        f"\th{block.level}\t{block.text}"
    )


def pick(blocks: list[Block], first: str, last: str, depth: int) -> IdentifiedRange:
    return IdentifiedRange(begin_id=id_of(blocks, first), end_id=id_of(blocks, last), depth=depth)


def found(*ranges: IdentifiedRange) -> IdentifiedHeadings:
    return IdentifiedHeadings(headings=list(ranges))


def heading(blocks: list[Block], first: str, last: str, depth: int, title: str) -> Heading:
    return Heading(
        begin_id=id_of(blocks, first), end_id=id_of(blocks, last), depth=depth, title=title
    )


def outline(*depths: int) -> list[Heading]:
    return [
        Heading(begin_id=index, end_id=index, depth=depth, title=f"h{index}")
        for index, depth in enumerate(depths)
    ]


def test_select_candidates_keeps_only_odl_heading_blocks() -> None:
    candidates = select_candidates(outline_blocks())

    expected = ["Overview", "Scope", "Limits", "Chapter 2 Threat"]
    assert texts_of(candidates) == expected, f"got {texts_of(candidates)}"


def test_select_candidates_ignores_large_fonts_and_short_lines() -> None:
    blocks = blocks_of(
        large_font_node("Big Title"), odl_node("Chapter 9"), heading_node("Real Heading")
    )

    candidates = select_candidates(blocks)

    assert texts_of(candidates) == ["Real Heading"], f"got {texts_of(candidates)}"


def test_select_candidates_keeps_heading_blocks_without_letters() -> None:
    candidates = select_candidates(blocks_of(heading_node("2.3"), odl_node("Body.")))

    assert texts_of(candidates) == ["2.3"], f"got {texts_of(candidates)}"


def test_window_blocks_adds_the_neighbours_of_each_candidate() -> None:
    blocks = outline_blocks()
    judged = [blocks[id_of(blocks, "Overview")]]

    shown = window_blocks(blocks, judged)

    expected = ["Chapter 1", "Overview", "Overview body."]
    assert texts_of(shown) == expected, f"got {texts_of(shown)}"


def test_window_blocks_shares_neighbours_between_adjacent_candidates() -> None:
    blocks = outline_blocks()
    judged = [blocks[id_of(blocks, "Scope")], blocks[id_of(blocks, "Limits")]]

    shown = window_blocks(blocks, judged)

    expected = ["Overview body.", "Scope", "Scope body.", "Limits", "Limits body."]
    assert texts_of(shown) == expected, f"got {texts_of(shown)}"


def test_window_blocks_clips_at_the_document_edges() -> None:
    blocks = blocks_of(heading_node("First"), heading_node("Last"))

    shown = window_blocks(blocks, blocks)

    assert texts_of(shown) == ["First", "Last"], f"got {texts_of(shown)}"


def test_recent_headings_is_empty_without_confirmed_headings() -> None:
    result = recent_headings([])

    assert result == [], f"got {result}"


def test_recent_headings_keeps_the_open_ancestor_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(headings, "RECENT_TAIL", 1)
    confirmed = outline(0, CHILD_DEPTH, GRANDCHILD_DEPTH, GRANDCHILD_DEPTH, GRANDCHILD_DEPTH)

    result = [heading.begin_id for heading in recent_headings(confirmed)]

    assert result == [0, 1, len(confirmed) - 1], f"got {result}"


def test_recent_headings_adds_the_last_tail_headings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(headings, "RECENT_TAIL", PAIR)
    confirmed = outline(0, CHILD_DEPTH, GRANDCHILD_DEPTH, GRANDCHILD_DEPTH, GRANDCHILD_DEPTH)

    result = [heading.begin_id for heading in recent_headings(confirmed)]

    assert result == [0, 1, len(confirmed) - PAIR, len(confirmed) - 1], f"got {result}"


def test_recent_headings_lists_a_heading_once() -> None:
    result = [heading.begin_id for heading in recent_headings(outline(0, CHILD_DEPTH))]

    assert result == [0, 1], f"got {result}"


def test_recent_headings_drops_deeper_ancestors_after_a_return_to_top_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headings, "RECENT_TAIL", 1)
    confirmed = outline(0, CHILD_DEPTH, GRANDCHILD_DEPTH, 0)

    result = [heading.begin_id for heading in recent_headings(confirmed)]

    assert result == [len(confirmed) - 1], f"got {result}"


def test_recent_headings_keeps_every_heading_of_a_list_shorter_than_the_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    confirmed = outline(0, CHILD_DEPTH, CHILD_DEPTH, CHILD_DEPTH)
    monkeypatch.setattr(headings, "RECENT_TAIL", len(confirmed) + 1)

    result = [heading.begin_id for heading in recent_headings(confirmed)]

    assert result == list(range(len(confirmed))), f"got {result}"


def test_recent_headings_without_a_tail_keeps_only_the_open_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headings, "RECENT_TAIL", 0)
    confirmed = outline(0, CHILD_DEPTH, CHILD_DEPTH, CHILD_DEPTH)

    result = [heading.begin_id for heading in recent_headings(confirmed)]

    assert result == [0, len(confirmed) - 1], f"got {result}"


def test_window_prompt_says_none_yet_without_recent_headings() -> None:
    prompt = window_prompt(window_of(outline_blocks(), ("Overview",)))

    expected_start = "RECENT HEADINGS\n(none yet)\n---\nCANDIDATES\n"
    assert prompt.startswith(expected_start), f"got {prompt!r}"


def test_window_line_carries_id_page_font_left_edge_mark_and_text() -> None:
    blocks = outline_blocks()
    overview = blocks[id_of(blocks, "Overview")]

    lines = window_prompt(window_of(blocks, ("Overview",))).split("\n")

    assert candidate_line(overview) in lines, f"got {lines}"
    context = next(line for line in lines if line.endswith("Chapter 1"))
    assert context.endswith("\t-\tChapter 1"), f"got {context!r}"


def test_window_line_marks_unjudged_heading_neighbours_as_context() -> None:
    blocks = blocks_of(heading_node("A"), heading_node("B"))

    lines = window_prompt(window_of(blocks, ("A",))).split("\n")

    assert lines[-1].endswith("\t-\tB"), f"got {lines[-1]!r}"


def test_window_line_truncates_text() -> None:
    blocks = blocks_of(heading_node("A" * (LINE_TEXT_CHARS + LINE_TEXT_CHARS)))

    lines = window_prompt(window_of(blocks, (blocks[0].text,))).split("\n")

    text = lines[-1].rsplit("\t", 1)[1]
    assert len(text) == LINE_TEXT_CHARS, f"text length was {len(text)}"


def test_window_prompt_lists_recent_headings_with_depth() -> None:
    blocks = outline_blocks()
    recent = [heading(blocks, "Chapter 1", "Overview", 0, "Chapter 1 Overview")]
    window = window_of(blocks, ("Scope",)).model_copy(update={"recent": recent})

    prompt = window_prompt(window)

    chapter = id_of(blocks, "Chapter 1")
    overview = id_of(blocks, "Overview")
    expected = f"RECENT HEADINGS\n{chapter}-{overview}\t0\tChapter 1 Overview\n---\n"
    assert expected in prompt, f"got {prompt!r}"


def test_ask_window_sends_the_system_and_window_prompts() -> None:
    window = window_of(outline_blocks(), ("Overview",))
    chat = fake_chat(found())

    result = ask_window(window, chat)

    assert result == [], f"got {result}"
    expected = PROMPTS.system("heading")
    assert chat.system_prompt(0) == expected, "system prompt is not the heading prompt"
    assert chat.human_prompt(0) == window_prompt(window), f"got {chat.human_prompt(0)!r}"
    expected_max_tokens = 2000
    assert chat.call_options[0]["max_tokens"] == expected_max_tokens, f"got {chat.call_options[0]}"


def test_ask_window_fails_when_llm_returns_no_structured_object() -> None:
    window = window_of(outline_blocks(), ("Overview",))
    chat = fake_chat({"ranges": []}, {"ranges": []})

    with pytest.raises(HeadingLLMError, match="window starting at block"):
        ask_window(window, chat)


def test_ask_window_asks_again_after_a_parser_failure() -> None:
    window = window_of(outline_blocks(), ("Overview",))
    chat = fake_chat("not json", IdentifiedHeadings(headings=[]))

    result = ask_window(window, chat)

    assert result == [], f"got {result}"
    assert chat.received == [chat.received[0]] * 2, f"got {chat.received}"


def test_ask_window_wraps_parser_failures_without_leaking_model_output() -> None:
    window = window_of(outline_blocks(), ("Overview",))
    answer = '{"ranges": "제5장 비밀 문서"}'
    chat = fake_chat(answer, answer)

    with pytest.raises(HeadingLLMError) as excinfo:
        ask_window(window, chat)

    assert "제5장 비밀 문서" not in str(excinfo.value), f"message leaked: {excinfo.value}"
    cause = excinfo.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause was {cause!r}"


def test_window_errors_accepts_valid_ranges() -> None:
    blocks = outline_blocks()
    window = window_of(blocks, ("Overview", "Scope", "Limits", "Chapter 2 Threat"))
    ranges = [
        pick(blocks, "Chapter 1", "Overview", 0),
        pick(blocks, "Scope", "Scope", CHILD_DEPTH),
        pick(blocks, "Limits", "Limits", CHILD_DEPTH),
        pick(blocks, "Chapter 2 Threat", "Chapter 2 Threat", 0),
    ]

    errors = window_errors(ranges, window)

    assert errors == [], f"got {errors}"


def test_window_errors_rejects_begin_after_end() -> None:
    blocks = outline_blocks()
    backwards = IdentifiedRange(
        begin_id=id_of(blocks, "Overview"), end_id=id_of(blocks, "Chapter 1"), depth=0
    )

    errors = window_errors([backwards], window_of(blocks, ("Overview",)))

    assert any("begins after it ends" in error for error in errors), f"got {errors}"


def test_window_errors_rejects_ids_outside_the_window() -> None:
    blocks = outline_blocks()

    errors = window_errors(
        [pick(blocks, "Scope", "Limits", 0)], window_of(blocks, ("Overview", "Scope"))
    )

    assert any("outside the window" in error for error in errors), f"got {errors}"


def test_window_errors_rejects_unknown_ids() -> None:
    blocks = outline_blocks()
    unknown = IdentifiedRange(begin_id=len(blocks), end_id=len(blocks), depth=0)

    errors = window_errors([unknown], window_of(blocks, ("Overview",)))

    assert any("outside the window" in error for error in errors), f"got {errors}"


def test_window_errors_rejects_a_range_with_a_gap_inside_the_window() -> None:
    blocks = outline_blocks()

    errors = window_errors(
        [pick(blocks, "Overview", "Limits", 0)], window_of(blocks, ("Overview", "Limits"))
    )

    assert any("outside the window" in error for error in errors), f"got {errors}"


def test_window_errors_accepts_a_range_made_of_context_lines_only() -> None:
    blocks = outline_blocks()

    errors = window_errors(
        [pick(blocks, "Chapter 1", "Chapter 1", 0)], window_of(blocks, ("Overview",))
    )

    assert errors == [], f"got {errors}"


def test_window_errors_rejects_overlapping_ranges() -> None:
    blocks = outline_blocks()
    ranges = [
        pick(blocks, "Chapter 1", "Overview", 0),
        pick(blocks, "Overview", "Scope", CHILD_DEPTH),
    ]

    errors = window_errors(ranges, window_of(blocks, ("Overview", "Scope")))

    assert any("does not come after" in error for error in errors), f"got {errors}"


def test_window_errors_rejects_reading_order_violation() -> None:
    blocks = outline_blocks()
    ranges = [pick(blocks, "Scope", "Scope", 0), pick(blocks, "Overview", "Overview", 0)]

    errors = window_errors(ranges, window_of(blocks, ("Overview", "Scope")))

    assert any("does not come after" in error for error in errors), f"got {errors}"


def test_window_errors_rejects_a_range_before_the_last_confirmed_heading() -> None:
    blocks = outline_blocks()
    recent = [heading(blocks, "Overview", "Overview", 0, "Overview")]
    window = window_of(blocks, ("Overview", "Scope")).model_copy(update={"recent": recent})

    errors = window_errors([pick(blocks, "Chapter 1", "Overview", 0)], window)

    assert any("does not come after" in error for error in errors), f"got {errors}"


def test_window_errors_ignores_depth() -> None:
    blocks = outline_blocks()

    errors = window_errors(
        [pick(blocks, "Overview", "Overview", GRANDCHILD_DEPTH)], window_of(blocks, ("Overview",))
    )

    assert errors == [], f"got {errors}"


def test_clamp_depth_keeps_a_depth_within_the_limit(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    blocks = outline_blocks()

    depth = clamp_depth(pick(blocks, "Scope", "Scope", CHILD_DEPTH), CHILD_DEPTH)

    assert depth == CHILD_DEPTH, f"got {depth}"
    assert "clamped" not in caplog.text, f"log was {caplog.text!r}"


def test_clamp_depth_lowers_a_depth_above_the_limit(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    blocks = outline_blocks()
    scope = id_of(blocks, "Scope")

    depth = clamp_depth(pick(blocks, "Scope", "Scope", GRANDCHILD_DEPTH), CHILD_DEPTH)

    assert depth == CHILD_DEPTH, f"got {depth}"
    expected = f"heading {scope}-{scope} depth {GRANDCHILD_DEPTH} clamped to {CHILD_DEPTH}"
    assert expected in caplog.text, f"log was {caplog.text!r}"


def test_clamp_depth_raises_a_negative_depth_to_zero(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    blocks = outline_blocks()

    depth = clamp_depth(pick(blocks, "Scope", "Scope", -CHILD_DEPTH), CHILD_DEPTH)

    assert depth == 0, f"got {depth}"
    assert "clamped to 0" in caplog.text, f"log was {caplog.text!r}"


def test_identify_headings_returns_empty_without_candidates() -> None:
    chat = fake_chat()

    result = identify_headings(blocks_of(odl_node("가 문장."), odl_node("나 문장.")), chat)

    assert result == [], f"got {result}"
    assert chat.received == [], f"LLM was called: {chat.received}"


def test_identify_headings_advances_by_window_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", PAIR)
    blocks = outline_blocks()
    chat = fake_chat(
        found(pick(blocks, "Chapter 1", "Overview", 0)),
        found(pick(blocks, "Limits", "Limits", CHILD_DEPTH)),
    )

    result = identify_headings(blocks, chat)

    expected = [
        heading(blocks, "Chapter 1", "Overview", 0, "Chapter 1 Overview"),
        heading(blocks, "Limits", "Limits", CHILD_DEPTH, "Limits"),
    ]
    assert result == expected, f"got {result}"
    assert chat.responses == [], f"unused responses: {chat.responses}"
    limits = blocks[id_of(blocks, "Limits")]
    assert candidate_line(limits) in chat.human_prompt(1).split("\n"), (
        f"got {chat.human_prompt(1)!r}"
    )


def test_confirmed_headings_are_carried_into_recent_headings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", PAIR)
    blocks = outline_blocks()
    chat = fake_chat(
        found(pick(blocks, "Chapter 1", "Overview", 0)),
        found(pick(blocks, "Limits", "Limits", CHILD_DEPTH)),
    )

    identify_headings(blocks, chat)

    chapter = id_of(blocks, "Chapter 1")
    overview = id_of(blocks, "Overview")
    expected = f"RECENT HEADINGS\n{chapter}-{overview}\t0\tChapter 1 Overview\n---"
    assert expected in chat.human_prompt(1), f"got {chat.human_prompt(1)!r}"


def test_recent_headings_in_the_prompt_keep_the_open_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", 1)
    monkeypatch.setattr(headings, "RECENT_TAIL", 1)
    blocks = outline_blocks()
    chat = fake_chat(
        found(pick(blocks, "Overview", "Overview", 0)),
        found(pick(blocks, "Scope", "Scope", CHILD_DEPTH)),
        found(pick(blocks, "Limits", "Limits", CHILD_DEPTH)),
        found(),
    )

    identify_headings(blocks, chat)

    overview = id_of(blocks, "Overview")
    scope = id_of(blocks, "Scope")
    limits = id_of(blocks, "Limits")
    prompt = chat.human_prompt(3)
    assert f"{overview}-{overview}\t0\tOverview" in prompt, f"got {prompt!r}"
    assert f"{limits}-{limits}\t{CHILD_DEPTH}\tLimits" in prompt, f"got {prompt!r}"
    assert f"{scope}-{scope}\t{CHILD_DEPTH}\tScope" not in prompt, f"got {prompt!r}"
    assert chat.responses == [], f"unused responses: {chat.responses}"


def test_identify_headings_skips_candidates_inside_a_confirmed_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", 1)
    blocks = blocks_of(
        odl_node("PART"), heading_node("TWO"), heading_node("Operations"), odl_node("Body.")
    )
    chat = fake_chat(found(pick(blocks, "PART", "Operations", 0)))

    result = identify_headings(blocks, chat)

    expected = [heading(blocks, "PART", "Operations", 0, "PART TWO Operations")]
    assert result == expected, f"got {result}"
    assert chat.responses == [], f"unused responses: {chat.responses}"


def test_identify_headings_forces_the_first_heading_to_depth_zero(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    blocks = outline_blocks()
    chat = fake_chat(found(pick(blocks, "Overview", "Overview", CHILD_DEPTH)))

    result = identify_headings(blocks, chat)

    assert result == [heading(blocks, "Overview", "Overview", 0, "Overview")], f"got {result}"
    assert "clamped to 0" in caplog.text, f"log was {caplog.text!r}"


def test_identify_headings_continues_the_depth_chain_from_the_clamped_value() -> None:
    blocks = outline_blocks()
    chat = fake_chat(
        found(
            pick(blocks, "Overview", "Overview", GRANDCHILD_DEPTH),
            pick(blocks, "Scope", "Scope", GRANDCHILD_DEPTH),
        )
    )

    result = identify_headings(blocks, chat)

    depths = [heading.depth for heading in result]
    assert depths == [0, CHILD_DEPTH], f"got {depths}"


def test_identify_headings_clamps_a_depth_jump_in_a_later_window(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", PAIR)
    blocks = outline_blocks()
    chat = fake_chat(
        found(pick(blocks, "Chapter 1", "Overview", 0)),
        found(pick(blocks, "Limits", "Limits", GRANDCHILD_DEPTH)),
    )

    result = identify_headings(blocks, chat)

    expected = [
        heading(blocks, "Chapter 1", "Overview", 0, "Chapter 1 Overview"),
        heading(blocks, "Limits", "Limits", CHILD_DEPTH, "Limits"),
    ]
    assert result == expected, f"got {result}"
    assert "clamped to 1" in caplog.text, f"log was {caplog.text!r}"


def test_identify_headings_falls_back_to_empty_on_a_window_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(headings, "WINDOW_CANDIDATES", PAIR)
    blocks = outline_blocks()
    chat = fake_chat(found(pick(blocks, "Overview", "Limits", 0)))

    result = identify_headings(blocks, chat)

    assert result == [], f"got {result}"
    assert "outside the window" in caplog.text, f"log was {caplog.text!r}"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"units": [{"begin_id": 0, "end_id": 0, "depth": 0}]},
        {"Headings": [{"begin_id": 0, "end_id": 0, "depth": 0}]},
    ],
)
def test_identified_headings_rejects_key_drift(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        IdentifiedHeadings.model_validate(payload)


def test_identified_headings_accepts_an_explicit_empty_list() -> None:
    parsed = IdentifiedHeadings.model_validate({"headings": []})

    assert parsed.headings == [], f"got {parsed.headings}"


def test_identified_range_requires_a_depth() -> None:
    with pytest.raises(ValidationError):
        IdentifiedRange.model_validate({"begin_id": 0, "end_id": 0})


def test_heading_format_names_every_response_field() -> None:
    text = HEADING_FORMAT_PATH.read_text(encoding="utf-8")

    for name in [*IdentifiedHeadings.model_fields, *IdentifiedRange.model_fields]:
        assert name in text, f"heading format does not name {name}"


def test_instructions_leave_the_output_format_to_the_format_file() -> None:
    text = HEADING_INSTRUCTIONS_PATH.read_text(encoding="utf-8")

    assert "JSON" not in text, "instructions name the JSON format"
    assert '"headings"' not in text, "instructions name the response key"

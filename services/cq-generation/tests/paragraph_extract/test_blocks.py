from odl_factory import (
    BODY_FONT_SIZE,
    FULL_LINE_RIGHT_EDGE,
    HEADING_LEVEL,
    LEFT_EDGE,
    blocks_of,
    full_line_node,
    heading_node,
    list_node,
    odl_document,
    odl_node,
    texts_of,
)

from paragraph_extract.blocks import flatten_blocks

NEXT_PAGE = 2


def test_flatten_keeps_only_text_block_types() -> None:
    blocks = blocks_of(
        odl_node("본문 문단"),
        odl_node("표 셀", "table"),
        odl_node("이미지", "image"),
        odl_node("그림 1. 설명", "caption"),
        odl_node("자유 텍스트", "text block"),
    )

    assert texts_of(blocks) == ["본문 문단", "자유 텍스트"], f"got {texts_of(blocks)}"


def test_flatten_reads_list_items_in_order() -> None:
    blocks = blocks_of(
        odl_node("머리 문단"),
        list_node(odl_node("(a) 첫", "list item"), odl_node("(b) 둘", "list item")),
    )

    assert texts_of(blocks) == ["머리 문단", "(a) 첫", "(b) 둘"], f"got {texts_of(blocks)}"


def test_flatten_reads_kids_before_the_next_sibling() -> None:
    parent = odl_node("A")
    parent["kids"] = [odl_node("A.1")]

    blocks = blocks_of(parent, odl_node("B"))

    assert texts_of(blocks) == ["A", "A.1", "B"], f"got {texts_of(blocks)}"


def test_flatten_drops_blank_page_filler() -> None:
    blocks = blocks_of(
        heading_node("Preface"),
        odl_node("서문 본문."),
        heading_node("This page intentionally left blank.", page=NEXT_PAGE),
        heading_node("Introduction", page=NEXT_PAGE),
    )

    assert texts_of(blocks) == ["Preface", "서문 본문.", "Introduction"], f"got {texts_of(blocks)}"


def test_flatten_detects_filler_by_text_not_by_page_emptiness() -> None:
    blocks = blocks_of(
        heading_node("Preface"),
        odl_node("5-181. 이 페이지의 유일한 문단.", page=NEXT_PAGE),
    )

    assert texts_of(blocks) == ["Preface", "5-181. 이 페이지의 유일한 문단."], (
        f"got {texts_of(blocks)}"
    )


def test_flatten_skips_nodes_without_bounding_box_or_content() -> None:
    no_box = odl_node("좌표 없음")
    del no_box["bounding box"]

    blocks = blocks_of(no_box, odl_node("   "), odl_node("남는 문단"))

    assert texts_of(blocks) == ["남는 문단"], f"got {texts_of(blocks)}"


def test_flatten_assigns_ids_by_position_after_filtering() -> None:
    blocks = blocks_of(odl_node("첫"), odl_node("표", "table"), odl_node("둘"))

    assert texts_of(blocks) == ["첫", "둘"], f"got {texts_of(blocks)}"
    ids = [block.id for block in blocks]
    assert ids == list(range(len(blocks))), f"ids were {ids}"


def test_flatten_maps_odl_fields_to_block() -> None:
    heading, body = blocks_of(
        heading_node("  Overview  ", page=NEXT_PAGE),
        full_line_node("body"),
    )

    assert heading.type == "heading", f"type was {heading.type}"
    assert heading.level == HEADING_LEVEL, f"level was {heading.level}"
    assert heading.page == NEXT_PAGE, f"page was {heading.page}"
    assert heading.x0 == LEFT_EDGE, f"x0 was {heading.x0}"
    assert heading.text == "Overview", f"text was {heading.text!r}"
    assert body.x1 == FULL_LINE_RIGHT_EDGE, f"x1 was {body.x1}"
    assert body.font_size == BODY_FONT_SIZE, f"font_size was {body.font_size}"
    assert body.level is None, f"level was {body.level}"


def test_flatten_returns_empty_list_for_document_without_text() -> None:
    blocks = flatten_blocks(odl_document(odl_node("표", "table")))

    assert blocks == [], f"got {blocks}"

from odl_factory import blocks_of, heading_node, id_of, odl_node, texts_of

from paragraph_extract.blocks import Block
from paragraph_extract.headings import Heading
from paragraph_extract.sections import SectionedBlock, assign_sections

BLOCKS = blocks_of(
    odl_node("Cover note."),
    odl_node("Chapter 1"),
    heading_node("Overview"),
    odl_node("Overview body."),
    heading_node("Scope"),
    odl_node("Scope body."),
    heading_node("Limits"),
    odl_node("Limits body."),
    heading_node("Chapter 2 Threat"),
    odl_node("Threat body."),
)


def heading(blocks: list[Block], first: str, last: str, depth: int, title: str) -> Heading:
    return Heading(
        begin_id=id_of(blocks, first), end_id=id_of(blocks, last), depth=depth, title=title
    )


HEADINGS = [
    heading(BLOCKS, "Chapter 1", "Overview", 0, "Chapter 1 Overview"),
    heading(BLOCKS, "Scope", "Scope", 1, "Scope"),
    heading(BLOCKS, "Limits", "Limits", 1, "Limits"),
    heading(BLOCKS, "Chapter 2 Threat", "Chapter 2 Threat", 0, "Chapter 2 Threat"),
]


def pairs(result: list[SectionedBlock]) -> list[tuple[str, list[str]]]:
    return [(item.block.text, item.heading_path) for item in result]


def test_blocks_before_the_first_heading_get_an_empty_path() -> None:
    result = pairs(assign_sections(BLOCKS, HEADINGS))

    assert result[0] == ("Cover note.", []), f"got {result[0]}"


def test_body_gets_the_path_of_its_enclosing_headings() -> None:
    result = pairs(assign_sections(BLOCKS, HEADINGS))

    expected = ("Scope body.", ["Chapter 1 Overview", "Scope"])
    assert expected in result, f"got {result}"


def test_sibling_heading_replaces_the_previous_sibling() -> None:
    result = pairs(assign_sections(BLOCKS, HEADINGS))

    expected = ("Limits body.", ["Chapter 1 Overview", "Limits"])
    assert expected in result, f"got {result}"


def test_shallower_heading_pops_deeper_levels() -> None:
    result = pairs(assign_sections(BLOCKS, HEADINGS))

    expected = ("Threat body.", ["Chapter 2 Threat"])
    assert expected in result, f"got {result}"


def test_heading_range_blocks_are_consumed() -> None:
    result = assign_sections(BLOCKS, HEADINGS)

    texts = texts_of([item.block for item in result])
    for consumed in ["Chapter 1", "Overview", "Scope", "Limits", "Chapter 2 Threat"]:
        assert consumed not in texts, f"{consumed} survived in {texts}"
    expected = [
        ("Cover note.", []),
        ("Overview body.", ["Chapter 1 Overview"]),
        ("Scope body.", ["Chapter 1 Overview", "Scope"]),
        ("Limits body.", ["Chapter 1 Overview", "Limits"]),
        ("Threat body.", ["Chapter 2 Threat"]),
    ]
    assert pairs(result) == expected, f"got {pairs(result)}"


def test_three_block_range_is_consumed_whole() -> None:
    blocks = blocks_of(
        odl_node("PART"), heading_node("TWO"), heading_node("Operations"), odl_node("Body.")
    )
    headings = [heading(blocks, "PART", "Operations", 0, "PART TWO Operations")]

    result = pairs(assign_sections(blocks, headings))

    assert result == [("Body.", ["PART TWO Operations"])], f"got {result}"


def test_without_headings_every_block_gets_an_empty_path() -> None:
    result = assign_sections(BLOCKS, [])

    assert all(item.heading_path == [] for item in result), f"got {pairs(result)}"
    assert len(result) == len(BLOCKS), f"got {len(result)} of {len(BLOCKS)} blocks"

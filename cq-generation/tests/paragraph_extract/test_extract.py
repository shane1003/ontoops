from http import HTTPStatus
from typing import Any

import httpx
import pytest
from fake_chat import FakeStructuredChat, fake_chat
from langchain_core.exceptions import ModelConnectionError
from odl_factory import (
    LEFT_EDGE,
    full_line_node,
    heading_node,
    id_of,
    indented_node,
    odl_document,
    odl_node,
)

from paragraph_extract import ExtractDependencies, Paragraph, extract
from paragraph_extract.blocks import flatten_blocks
from paragraph_extract.errors import (
    HeadingLLMError,
    NoTextBlocksError,
    OdlConversionError,
)
from paragraph_extract.headings import IdentifiedHeadings, IdentifiedRange

PDF_BYTES = b"%PDF-1.7 fake"
CHILD_DEPTH = 1
LONG_LINE = "The force conducts operations in depth across the whole area."
INDENT_STEP = 18.0

DOCUMENT = odl_document(
    odl_node("Cover note."),
    odl_node("Chapter 1"),
    heading_node("Overview"),
    full_line_node("The force conducts"),
    odl_node("operations."),
    heading_node("Scope"),
    odl_node("Scope body."),
)
BLOCKS = flatten_blocks(DOCUMENT)
PARAGRAPH_COMPLETION = (
    f'{id_of(BLOCKS, "The force conducts")}, {id_of(BLOCKS, "operations.")}]], "skipped": []}}'
)


def serving(document: dict[str, Any]) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(HTTPStatus.OK, json=document))


def heading_answer() -> IdentifiedHeadings:
    chapter = id_of(BLOCKS, "Chapter 1")
    scope = id_of(BLOCKS, "Scope")
    return IdentifiedHeadings(
        headings=[
            IdentifiedRange(begin_id=chapter, end_id=id_of(BLOCKS, "Overview"), depth=0),
            IdentifiedRange(begin_id=scope, end_id=scope, depth=CHILD_DEPTH),
        ]
    )


def run(document: dict[str, Any], chat: FakeStructuredChat) -> list[Paragraph]:
    return extract(PDF_BYTES, ExtractDependencies(chat=chat, odl_transport=serving(document)))


def test_extract_returns_paragraphs_with_heading_paths_end_to_end() -> None:
    chat = fake_chat(heading_answer(), PARAGRAPH_COMPLETION)

    result = run(DOCUMENT, chat)

    assert chat.responses == [], f"unused responses: {chat.responses}"

    expected = [
        Paragraph(seq=0, heading_path=[], pages=[1], text="Cover note."),
        Paragraph(
            seq=1,
            heading_path=["Chapter 1 Overview"],
            pages=[1],
            text="The force conducts operations.",
        ),
        Paragraph(
            seq=2, heading_path=["Chapter 1 Overview", "Scope"], pages=[1], text="Scope body."
        ),
    ]
    assert result == expected, f"got {result}"


def test_extract_without_headings_skips_the_llm() -> None:
    chat = fake_chat()

    result = run(odl_document(odl_node("가.")), chat)

    expected = [Paragraph(seq=0, heading_path=[], pages=[1], text="가.")]
    assert result == expected, f"got {result}"
    assert chat.received == [], f"LLM was called: {chat.received}"


def test_extract_propagates_odl_conversion_error() -> None:
    chat = fake_chat()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(HTTPStatus.INTERNAL_SERVER_ERROR, text="java failed")
    )

    with pytest.raises(OdlConversionError):
        extract(PDF_BYTES, ExtractDependencies(chat=chat, odl_transport=transport))

    assert chat.received == [], f"LLM was called: {chat.received}"


def test_extract_raises_when_odl_output_has_no_text_blocks() -> None:
    with pytest.raises(NoTextBlocksError):
        run(odl_document(odl_node("표 셀", "table")), fake_chat())


def test_extract_propagates_heading_llm_error() -> None:
    with pytest.raises(HeadingLLMError):
        run(DOCUMENT, fake_chat({"ranges": []}, {"ranges": []}))


def test_extract_propagates_paragraph_model_errors() -> None:
    chat = fake_chat(heading_answer(), ModelConnectionError("unreachable"))

    with pytest.raises(ModelConnectionError):
        run(DOCUMENT, chat)


def test_extract_measures_bullet_depth_from_the_whole_document() -> None:
    document = odl_document(
        indented_node(LONG_LINE, LEFT_EDGE),
        indented_node("• a", LEFT_EDGE),
        indented_node("• b", LEFT_EDGE + INDENT_STEP),
    )
    blocks = flatten_blocks(document)
    id_long, id_a, id_b = (id_of(blocks, text) for text in (LONG_LINE, "• a", "• b"))
    chat = fake_chat(f'{id_long}], [{id_a}, {id_b}]], "skipped": []}}')

    result = run(document, chat)

    texts = [paragraph.text for paragraph in result]
    assert texts == [LONG_LINE, "  • a\n    • b"], f"got {texts}"
    assert chat.responses == [], f"unused responses: {chat.responses}"

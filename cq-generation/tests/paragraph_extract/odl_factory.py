from typing import Any

from paragraph_extract.blocks import Block, flatten_blocks

LEFT_EDGE = 72.0  # 1-inch margin on US letter
FULL_LINE_RIGHT_EDGE = 510.0  # a body line that runs to the right margin
SHORT_LINE_RIGHT_EDGE = 300.0  # a line that ends well before the margin
LINE_BOTTOM = 0.0
LINE_TOP = 10.0
BODY_FONT_SIZE = 10.5
HEADING_FONT_SIZE = 16.0
HEADING_LEVEL = 2


def odl_node(text: str, node_type: str = "paragraph", page: int = 1) -> dict[str, Any]:
    """Short-line ODL node with font size BODY_FONT_SIZE."""
    return {
        "type": node_type,
        "page number": page,
        "bounding box": [LEFT_EDGE, LINE_BOTTOM, SHORT_LINE_RIGHT_EDGE, LINE_TOP],
        "font size": BODY_FONT_SIZE,
        "content": text,
    }


def indented_node(text: str, x0: float, page: int = 1) -> dict[str, Any]:
    """Short-line paragraph node whose left edge is x0."""
    node = odl_node(text, "paragraph", page)
    node["bounding box"] = [x0, LINE_BOTTOM, SHORT_LINE_RIGHT_EDGE, LINE_TOP]
    return node


def full_line_node(text: str, page: int = 1) -> dict[str, Any]:
    """Paragraph node whose line runs to the right margin."""
    node = odl_node(text, "paragraph", page)
    node["bounding box"] = [LEFT_EDGE, LINE_BOTTOM, FULL_LINE_RIGHT_EDGE, LINE_TOP]
    return node


def heading_node(text: str, page: int = 1) -> dict[str, Any]:
    """Heading node with HEADING_LEVEL and HEADING_FONT_SIZE."""
    node = odl_node(text, "heading", page)
    node["heading level"] = HEADING_LEVEL
    node["font size"] = HEADING_FONT_SIZE
    return node


def large_font_node(text: str) -> dict[str, Any]:
    """Paragraph node set in HEADING_FONT_SIZE, on page 1."""
    node = odl_node(text)
    node["font size"] = HEADING_FONT_SIZE
    return node


def list_node(*items: dict[str, Any]) -> dict[str, Any]:
    """Text-less list container holding the given items."""
    return {
        "type": "list",
        "page number": 1,
        "bounding box": [LEFT_EDGE, LINE_BOTTOM, SHORT_LINE_RIGHT_EDGE, LINE_TOP],
        "list items": list(items),
    }


def odl_document(*kids: dict[str, Any]) -> dict[str, Any]:
    """ODL document root holding the given kids."""
    return {"kids": list(kids)}


def blocks_of(*kids: dict[str, Any]) -> list[Block]:
    """Flattened blocks of an ODL document made of the given kids."""
    return flatten_blocks(odl_document(*kids))


def id_of(blocks: list[Block], text: str) -> int:
    """Id of the first block with exactly this text."""
    return next(block.id for block in blocks if block.text == text)


def texts_of(blocks: list[Block]) -> list[str]:
    """Texts of the blocks, for comparing against expectations."""
    return [block.text for block in blocks]

import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from paragraph_extract.config import TEXT_BLOCK_TYPES

# ODL prints "intentionally left blank" filler as heading blocks, which would become candidates.
_FILLER = re.compile(r"intentionally\s+left\s+blank", re.IGNORECASE)


class Block(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    type: str
    level: int | None
    page: int
    x0: float
    x1: float
    y0: float
    y1: float
    font: str | None
    font_size: float | None
    text: str


def flatten_blocks(odl: dict[str, Any]) -> list[Block]:
    """Lists the text blocks of an ODL document in reading order.

    Returns:
        Blocks whose ids are their positions in the list.
    """
    blocks: list[Block] = []
    stack = list(reversed(odl.get("kids") or []))
    while stack:
        node = stack.pop()
        stack.extend(reversed((node.get("kids") or []) + (node.get("list items") or [])))
        if node.get("type") not in TEXT_BLOCK_TYPES:
            continue
        content = (node.get("content") or "").strip()
        if not content:
            continue
        if not node.get("bounding box") or not node.get("page number"):
            continue
        if _FILLER.search(content):
            continue
        x0, y0, x1, y1 = node["bounding box"]
        blocks.append(
            Block(
                id=len(blocks),
                type=node["type"],
                level=node.get("heading level"),
                page=node["page number"],
                x0=float(x0),
                x1=float(x1),
                y0=float(y0),
                y1=float(y1),
                font=node.get("font"),
                font_size=node.get("font size"),
                text=content,
            )
        )
    return blocks

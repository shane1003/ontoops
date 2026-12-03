from pydantic import BaseModel

from paragraph_extract.blocks import Block
from paragraph_extract.headings import Heading


class SectionedBlock(BaseModel):
    block: Block
    heading_path: list[str]


def assign_sections(blocks: list[Block], headings: list[Heading]) -> list[SectionedBlock]:
    """Gives each body block its heading path.

    Returns:
        The body blocks with their heading paths; heading blocks are left out.
    """
    heading_at = {heading.begin_id: heading for heading in headings}
    consumed: set[int] = set()
    for heading in headings:
        consumed.update(range(heading.begin_id + 1, heading.end_id + 1))
    path: list[str] = []
    sectioned: list[SectionedBlock] = []
    for block in blocks:
        if block.id in consumed:
            continue
        heading = heading_at.get(block.id)
        if heading is not None:
            del path[heading.depth :]
            path.append(heading.title)
            continue
        sectioned.append(SectionedBlock(block=block, heading_path=list(path)))
    return sectioned

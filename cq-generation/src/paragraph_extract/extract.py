from dataclasses import dataclass

import httpx
from langchain_core.language_models import BaseChatModel

from llm.client import build_chat_model
from llm.config import get_settings
from paragraph_extract.blocks import flatten_blocks
from paragraph_extract.errors import NoTextBlocksError
from paragraph_extract.headings import identify_headings
from paragraph_extract.odl_client import convert_pdf
from paragraph_extract.paragraphs import Paragraph, merge_paragraphs, page_margins
from paragraph_extract.sections import assign_sections


@dataclass(frozen=True)
class ExtractDependencies:
    chat: BaseChatModel
    odl_transport: httpx.BaseTransport | None = None


def extract(pdf_bytes: bytes, dependencies: ExtractDependencies | None = None) -> list[Paragraph]:
    """Turns PDF bytes into paragraphs that carry their heading path.

    Raises:
        NoTextBlocksError: when the ODL output holds no text block.
    """
    dependencies = dependencies or ExtractDependencies(chat=build_chat_model(get_settings()))
    odl = convert_pdf(pdf_bytes, dependencies.odl_transport)
    blocks = flatten_blocks(odl)
    if not blocks:
        raise NoTextBlocksError("ODL output has no text blocks to extract paragraphs from")
    headings = identify_headings(blocks, dependencies.chat)
    sectioned = assign_sections(blocks, headings)
    return merge_paragraphs(sectioned, dependencies.chat, page_margins(blocks))

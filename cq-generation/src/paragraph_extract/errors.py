class ParagraphExtractError(Exception):
    """Base error of the paragraph_extract module."""


class OdlConversionError(ParagraphExtractError):
    """The ODL container did not return a usable ODL JSON object."""


class NoTextBlocksError(ParagraphExtractError):
    """The ODL output holds no text block to extract paragraphs from."""


class HeadingLLMError(ParagraphExtractError):
    """The heading LLM did not return a parseable structured object."""

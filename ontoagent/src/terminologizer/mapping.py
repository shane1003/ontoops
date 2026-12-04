from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from llm.fuse import FusedCall, fused
from llm.prompt import render_sections
from terminologizer.config import MAP_MAX_ITEMS, MAP_MAX_TOKENS, NO_SECTION, PROMPTS
from terminologizer.errors import TripleMapLLMError
from terminologizer.models import SourceParagraph, Triples

MAP_TRIPLES = "map_triples"
MAP_FAILURE = "map_triples returned no parseable object"


def map_triples(paragraph: SourceParagraph, chat: BaseChatModel) -> Triples:
    """Maps one paragraph's statements to annotated triples and keeps the spans that state nothing.

    Raises:
        TripleMapLLMError: when the model output does not parse.

    Note:
        The error message is fixed and chains the parser error, so model output never appears in it.
    """
    user = render_sections(
        {"PARAGRAPH": paragraph.text, "SECTION": "\n".join(paragraph.heading_path) or NO_SECTION}
    )
    call = FusedCall(
        name=MAP_TRIPLES,
        system=PROMPTS.system(MAP_TRIPLES),
        user=user,
        schema=Triples,
        max_tokens=MAP_MAX_TOKENS,
        max_items=MAP_MAX_ITEMS,
    )
    try:
        return fused(chat, call)
    except OutputParserException as error:
        raise TripleMapLLMError(MAP_FAILURE) from error

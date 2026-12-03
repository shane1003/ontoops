from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from llm.fuse import FusedCall, fused
from llm.prompt import render_sections
from terminologizer.config import CHECK_MAX_TOKENS, NO_SECTION, PROMPTS
from terminologizer.errors import GroundedCheckLLMError
from terminologizer.models import GroundedVerdict, GroundingRequest

CHECK_GROUNDED = "check_grounded"
GROUNDED_FAILURE = "check_grounded returned no parseable object"


def check_grounded(request: GroundingRequest, chat: BaseChatModel) -> GroundedVerdict:
    """Judges whether the paragraph states the triple.

    Raises:
        GroundedCheckLLMError: when the model output does not parse.

    Note:
        The triple closes the message so a reader of the trace sees the paragraph first. The error
        message is fixed and chains the parser error, so model output never appears in it.
    """
    paragraph = request.paragraph
    triple = request.triple
    user = render_sections(
        {
            "PARAGRAPH": paragraph.text,
            "SECTION": "\n".join(paragraph.heading_path) or NO_SECTION,
            "SUBJECT": triple.subject,
            "PREDICATE": triple.predicate,
            "OBJECT": triple.object,
        }
    )
    call = FusedCall(
        name=CHECK_GROUNDED,
        system=PROMPTS.system(CHECK_GROUNDED),
        user=user,
        schema=GroundedVerdict,
        max_tokens=CHECK_MAX_TOKENS,
    )
    try:
        return fused(chat, call)
    except OutputParserException as error:
        raise GroundedCheckLLMError(GROUNDED_FAILURE) from error

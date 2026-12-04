from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from cq_generator.config import GENERATE_MAX_ITEMS, GENERATE_MAX_TOKENS, PROMPTS
from cq_generator.errors import CQLLMError
from cq_generator.models import GeneratedCQs, QAPair, SourceParagraph
from llm.fuse import FusedCall, fused, reason
from llm.prompt import render_sections

GENERATE = "generate"


def generate_cqs(paragraph: SourceParagraph, chat: BaseChatModel) -> list[QAPair]:
    """Asks the model for the competency questions one paragraph can answer.

    Returns:
        The question and answer pairs, possibly none.

    Raises:
        CQLLMError: when the answer runs away or does not parse.
    """
    heading = " > ".join(paragraph.heading_path) or "(none)"
    user = render_sections({"HEADING PATH": heading, "PARAGRAPH": paragraph.text})
    call = FusedCall(
        name=GENERATE,
        system=PROMPTS.system(GENERATE),
        user=user,
        schema=GeneratedCQs,
        max_tokens=GENERATE_MAX_TOKENS,
        max_items=GENERATE_MAX_ITEMS,
    )
    try:
        answer = fused(chat, call)
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error
    return [QAPair(question=pair.question, answer=pair.answer) for pair in answer.questions]

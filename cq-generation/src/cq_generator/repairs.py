from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from cq_generator.config import (
    MIN_SPLIT_PARTS,
    PROMPTS,
    REPHRASE_MAX_TOKENS,
    SPLIT_MAX_ITEMS,
    SPLIT_MAX_TOKENS,
)
from cq_generator.errors import CQLLMError
from cq_generator.models import QAPair, Rephrased, RephraseRequest, SplitCQs
from llm.fuse import FusedCall, fused, reason
from llm.prompt import render_sections

REPHRASE = "rephrase"
SPLIT = "split"


def rephrase(request: RephraseRequest, chat: BaseChatModel) -> QAPair | None:
    """Rewrites an ill-posed question from its paragraph.

    Returns:
        The repaired pair, or None when the model cannot fix it or returns it unchanged.
    """
    user = render_sections(
        {
            "QUESTION": request.pair.question,
            "ANSWER": request.pair.answer,
            "REASON": request.reason,
            "PARAGRAPH": request.paragraph_text,
        }
    )
    call = FusedCall(
        name=REPHRASE,
        system=PROMPTS.system(REPHRASE),
        user=user,
        schema=Rephrased,
        max_tokens=REPHRASE_MAX_TOKENS,
    )
    try:
        result = fused(chat, call)
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error
    if result.question is None or result.question == request.pair.question:
        return None
    answer = result.answer if result.answer is not None else request.pair.answer
    return QAPair(question=result.question, answer=answer)


def split(pair: QAPair, chat: BaseChatModel) -> list[QAPair]:
    """Splits a composite pair using the pair only, so parts never draw on outside text.

    Returns:
        Two or more pairs, or an empty list when the model gives fewer than two.
    """
    user = render_sections({"QUESTION": pair.question, "ANSWER": pair.answer})
    call = FusedCall(
        name=SPLIT,
        system=PROMPTS.system(SPLIT),
        user=user,
        schema=SplitCQs,
        max_tokens=SPLIT_MAX_TOKENS,
        max_items=SPLIT_MAX_ITEMS,
    )
    try:
        parts = fused(chat, call).questions
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error
    if len(parts) < MIN_SPLIT_PARTS:
        return []
    return [QAPair(question=part.question, answer=part.answer or "") for part in parts]

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from cq_generator.config import PROMPTS, REANSWER_MAX_TOKENS, REWRITE_MAX_TOKENS
from cq_generator.errors import CQLLMError
from cq_generator.models import FeedbackRequest, GeneratedPair, QAPair, ReanswerResult
from llm.fuse import FusedCall, fused, reason
from llm.prompt import render_sections

REWRITE = "rewrite"
REANSWER = "reanswer"


def feedback_message(request: FeedbackRequest) -> str:
    """Builds the user message both regenerations share, so they see the same evidence."""
    return render_sections(
        {
            "QUESTION": request.pair.question,
            "ANSWER": request.pair.answer,
            "FEEDBACK": request.feedback or "(none given)",
            "PARAGRAPH": request.paragraph_text,
        }
    )


def rewrite(request: FeedbackRequest, chat: BaseChatModel) -> QAPair:
    """Rewrites the question and answer following the reviewer's feedback."""
    call = FusedCall(
        name=REWRITE,
        system=PROMPTS.system(REWRITE),
        user=feedback_message(request),
        schema=GeneratedPair,
        max_tokens=REWRITE_MAX_TOKENS,
    )
    try:
        pair = fused(chat, call)
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error
    return QAPair(question=pair.question, answer=pair.answer)


def reanswer(request: FeedbackRequest, chat: BaseChatModel) -> QAPair:
    """Rewrites the answer only.

    Returns:
        The original question, character for character, with the new answer.
    """
    call = FusedCall(
        name=REANSWER,
        system=PROMPTS.system(REANSWER),
        user=feedback_message(request),
        schema=ReanswerResult,
        max_tokens=REANSWER_MAX_TOKENS,
    )
    try:
        result = fused(chat, call)
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error
    return QAPair(question=request.pair.question, answer=result.answer)

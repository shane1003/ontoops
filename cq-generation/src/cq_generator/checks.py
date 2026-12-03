from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from cq_generator.config import CHECK_MAX_TOKENS, PROMPTS
from cq_generator.errors import CQLLMError
from cq_generator.models import CheckVerdict, QAPair
from llm.fuse import FusedCall, fused, reason
from llm.prompt import render_sections


def check_call(name: str, user: str) -> FusedCall[CheckVerdict]:
    """Builds one quality check from its prompt name and its user message."""
    return FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=user,
        schema=CheckVerdict,
        max_tokens=CHECK_MAX_TOKENS,
    )


def verdict(chat: BaseChatModel, call: FusedCall[CheckVerdict]) -> CheckVerdict:
    """Asks one quality check.

    Raises:
        CQLLMError: when the answer runs away or does not parse.
    """
    try:
        return fused(chat, call)
    except OutputParserException as error:
        raise CQLLMError(reason(error)) from error


def check_ill_posed(pair: QAPair, chat: BaseChatModel) -> CheckVerdict:
    """Judges whether the question alone fixes its answer; the answer is context only."""
    user = render_sections({"QUESTION": pair.question, "ANSWER": pair.answer})
    return verdict(chat, check_call("check_ill_posed", user))


def check_composite_question(pair: QAPair, chat: BaseChatModel) -> CheckVerdict:
    """Judges whether the question asks several things, without the answer.

    Note:
        A list answer never makes a single question look composite.
    """
    user = render_sections({"QUESTION": pair.question})
    return verdict(chat, check_call("check_composite_question", user))


def check_composite_answer(pair: QAPair, chat: BaseChatModel) -> CheckVerdict:
    """Judges whether the answer holds several facts, from the answer text alone."""
    user = render_sections({"ANSWER": pair.answer})
    return verdict(chat, check_call("check_composite_answer", user))

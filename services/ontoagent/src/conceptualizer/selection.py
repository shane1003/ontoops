from uuid import UUID

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import ANSWER_MAX_TOKENS, CHOICE_MAX_TOKENS, JUDGE_MAX_TOKENS, PROMPTS
from conceptualizer.errors import SelectionLLMError
from conceptualizer.models import (
    AnsweredQuestion,
    AnswerVerdict,
    JudgeRequest,
    ListedTriple,
    QuestionAnswer,
    QuestionTriples,
    SupportJudgement,
    SupportRequest,
    TripleChoice,
)
from llm.fuse import FusedCall, fused


def render_triple(triple: ListedTriple) -> str:
    return f"({triple.subject} | {triple.predicate} | {triple.object})"


def labeled(request: QuestionTriples) -> tuple[dict[str, UUID], str]:
    """Labels the triples t1, t2, ... in list order and writes the message that lists them.

    Returns:
        Each label's triple id, and the message.

    Note:
        The model sees short labels instead of ids because it copies labels back more reliably.
    """
    labels = {f"t{index}": item for index, item in enumerate(request.triples, start=1)}
    listing = "\n".join(f"{label}: {render_triple(item)}" for label, item in labels.items())
    ids = {label: item.triple_id for label, item in labels.items()}
    return ids, f"Question: {request.question}\n\nTriples:\n{listing}"


def picked(ids: dict[str, UUID], answered: list[str]) -> list[UUID]:
    """Maps answered labels back to ids in list order, dropping unlisted and repeated labels."""
    wanted = set(answered)
    return [triple_id for label, triple_id in ids.items() if label in wanted]


def select_triples(request: QuestionTriples, chat: BaseChatModel) -> list[UUID]:
    """Selects the listed triples needed to answer the question, without seeing its answer.

    Returns:
        The chosen triple ids in list order.

    Raises:
        SelectionLLMError: when the model output does not parse. The message is fixed and chains
            the parser error, so model output never appears in it.
    """
    name = "select_triples"
    ids, user = labeled(request)
    call = FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=user,
        schema=TripleChoice,
        max_tokens=CHOICE_MAX_TOKENS,
    )
    try:
        choice = fused(chat, call)
    except OutputParserException as error:
        raise SelectionLLMError(f"{name} returned no parseable object") from error
    return picked(ids, choice.triples)


def answer_question(request: QuestionTriples, chat: BaseChatModel) -> AnsweredQuestion:
    """Answers the question from the listed triples alone and cites the triples it used.

    Returns:
        The answer and the cited triple ids in list order; no answer and no ids when the model
        says the triples do not answer the question or gives a blank answer.

    Raises:
        SelectionLLMError: when the model output does not parse.
    """
    name = "answer_question"
    ids, user = labeled(request)
    call = FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=user,
        schema=QuestionAnswer,
        max_tokens=ANSWER_MAX_TOKENS,
    )
    try:
        answered = fused(chat, call)
    except OutputParserException as error:
        raise SelectionLLMError(f"{name} returned no parseable object") from error
    if not answered.answerable or answered.answer is None:
        return AnsweredQuestion(answer=None, used_ids=[])
    return AnsweredQuestion(answer=answered.answer, used_ids=picked(ids, answered.used))


def judge_answer(request: JudgeRequest, chat: BaseChatModel) -> bool:
    """Grades a candidate answer against the reference answer to the question.

    Raises:
        SelectionLLMError: when the model output does not parse.
    """
    name = "judge_answer"
    user = (
        f"Question: {request.question}\n"
        f"Reference answer: {request.reference}\n"
        f"Candidate answer: {request.candidate}"
    )
    call = FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=user,
        schema=AnswerVerdict,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    try:
        verdict = fused(chat, call)
    except OutputParserException as error:
        raise SelectionLLMError(f"{name} returned no parseable object") from error
    return verdict.correct


def judge_support(request: SupportRequest, chat: BaseChatModel) -> SupportJudgement:
    """Selects triples for one CQ, answers it from them, and grades the answer against its own.

    Returns:
        The chosen ids, the answer, the cited ids and the verdict. Nothing chosen skips the
        answer and the grade; no answer skips the grade; both count as wrong.

    Raises:
        SelectionLLMError: when any of the three calls does not parse; earlier results are lost.

    Note:
        Only the grade sees the gold answer, so the triples are chosen and used as if the
        question were open.
    """
    question = request.question
    chosen = select_triples(QuestionTriples(question=question, triples=request.triples), chat)
    if not chosen:
        return SupportJudgement(chosen_ids=[], answer=None, used_ids=[], correct=False)
    kept = set(chosen)
    listed = [item for item in request.triples if item.triple_id in kept]
    answered = answer_question(QuestionTriples(question=question, triples=listed), chat)
    if answered.answer is None:
        return SupportJudgement(chosen_ids=chosen, answer=None, used_ids=[], correct=False)
    correct = judge_answer(
        JudgeRequest(question=question, reference=request.answer, candidate=answered.answer), chat
    )
    return SupportJudgement(
        chosen_ids=chosen, answer=answered.answer, used_ids=answered.used_ids, correct=correct
    )

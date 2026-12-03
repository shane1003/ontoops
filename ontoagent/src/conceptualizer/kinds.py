from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import KIND_MAX_TOKENS, NUMBERED_ITEMS_FACTOR, PROMPTS
from conceptualizer.errors import KindLLMError
from conceptualizer.models import KindRequest, NumberedKinds, TripleKind
from llm.fuse import FusedCall, fused


def label_kinds(request: KindRequest, chat: BaseChatModel) -> list[TripleKind]:
    """Labels each listed triple with the kind of knowledge it states.

    Args:
        request: The paragraph text, its heading path and its supported triples.
        chat: The chat model asked once.

    Returns:
        One kind per listed triple, in list order.

    Raises:
        KindLLMError: when the model output does not parse or does not number the triples from 1
            in list order, one entry each.

    Note:
        The message is the heading lines and the paragraph text, a blank line, then the triples
        numbered from 1. Kinds are matched to triples by position; the numbers only confirm the
        order. The error messages are fixed, so model output never appears in them.
    """
    name = "label_kinds"
    passage = "\n".join([*request.heading_path, request.text])
    listing = "\n".join(
        f"{number}. {triple.subject} | {triple.predicate} | {triple.object}"
        for number, triple in enumerate(request.triples, start=1)
    )
    call = FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=f"{passage}\n\n{listing}",
        schema=NumberedKinds,
        max_tokens=KIND_MAX_TOKENS,
        max_items=NUMBERED_ITEMS_FACTOR * len(request.triples),
    )
    try:
        answer = fused(chat, call)
    except OutputParserException as error:
        raise KindLLMError(f"{name} returned no parseable object") from error
    numbers = [item.number for item in answer.kinds]
    if numbers != list(range(1, len(request.triples) + 1)):
        raise KindLLMError(f"{name} did not label each triple once in order")
    return [item.kind for item in answer.kinds]

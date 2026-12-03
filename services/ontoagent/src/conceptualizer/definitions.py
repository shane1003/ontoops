from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import DEFINE_MAX_TOKENS, NO_SECTION, NUMBERED_ITEMS_FACTOR, PROMPTS
from conceptualizer.errors import DefinitionLLMError
from conceptualizer.models import DefinitionRequest, Definitions
from llm.fuse import FusedCall, fused

DEFINE_PREDICATES = "define_predicates"
DEFINE_FAILURE = "define_predicates returned no parseable object"


def define_predicates(request: DefinitionRequest, chat: BaseChatModel) -> list[str]:
    """Defines the predicate of each listed triple.

    Returns:
        One definition per listed triple in list order, empty where the model gave none.

    Raises:
        DefinitionLLMError: when the model output does not parse.

    Note:
        Triples are numbered from 1 and the model answers by number. The error message is fixed and
        chains the parser error, so model output never appears in it.
    """
    lines = []
    for number, triple in enumerate(request.triples, start=1):
        line = f"{number}. {triple.subject} | {triple.predicate} | {triple.object}"
        if triple.annotation:
            line = f"{line}  ({triple.annotation})"
        lines.append(line)
    section = "\n".join(request.heading_path) or NO_SECTION
    listing = "\n".join(lines)
    user = f"SECTION\n{section}\n---\nPARAGRAPH\n{request.text}\n---\nTRIPLES\n{listing}"
    call = FusedCall(
        name=DEFINE_PREDICATES,
        system=PROMPTS.system(DEFINE_PREDICATES),
        user=user,
        schema=Definitions,
        max_tokens=DEFINE_MAX_TOKENS,
        max_items=NUMBERED_ITEMS_FACTOR * len(request.triples),
    )
    try:
        answer = fused(chat, call)
    except OutputParserException as error:
        raise DefinitionLLMError(DEFINE_FAILURE) from error
    by_number = {item.number: item.definition for item in answer.definitions}
    return [by_number.get(number, "") for number in range(1, len(request.triples) + 1)]

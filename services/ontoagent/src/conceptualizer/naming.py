from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import CHOICE_MAX_TOKENS, PROMPTS
from conceptualizer.errors import NameChoiceLLMError
from conceptualizer.models import NameChoice, WordCluster
from llm.fuse import FusedCall, fused

CHOOSE_NAME = "choose_name"
NAME_FAILURE = "choose_name returned no parseable object"


def choose_name(cluster: WordCluster, chat: BaseChatModel) -> NameChoice:
    """Splits a cluster of two or more words into pref, alter and hidden, each word in one list.

    Returns:
        The choice, whose pref is always a member of the cluster.

    Raises:
        NameChoiceLLMError: when the model output does not parse.
    """
    # The model's pick follows list order, so members go in one order: by count, then COLLATE "C".
    members = sorted(cluster.members, key=lambda item: (-item.occurrences, item.word.encode()))
    listing = "\n".join(f"- {item.word} (x{item.occurrences})" for item in members)
    call = FusedCall(
        name=CHOOSE_NAME,
        system=PROMPTS.system(CHOOSE_NAME),
        user=f"Members:\n{listing}",
        schema=NameChoice,
        max_tokens=CHOICE_MAX_TOKENS,
    )
    try:
        answer = fused(chat, call)
    except OutputParserException as error:
        raise NameChoiceLLMError(NAME_FAILURE) from error
    words = [item.word for item in members]
    pref = answer.pref
    if pref not in words:
        pref = members[0].word
    hidden_set = set(answer.hidden) - set(answer.alter)
    hidden = [word for word in words if word != pref and word in hidden_set]
    alter = [word for word in words if word != pref and word not in hidden_set]
    return NameChoice(pref=pref, alter=alter, hidden=hidden)

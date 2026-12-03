import re
from collections import Counter, defaultdict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import (
    LEXICON_MAX_ITEMS,
    LEXICON_MAX_TOKENS,
    PROMPTS,
    SLOT_OBJECT,
    SLOT_SUBJECT,
    WORD_KIND_ORDER,
)
from conceptualizer.errors import LexiconLLMError
from conceptualizer.models import (
    LexiconEntry,
    LexiconRequest,
    ListedTriple,
    ListedWord,
    ListedWords,
    SlotText,
    SlotWord,
    SourcedWord,
    WordSource,
)
from llm.fuse import FusedCall, fused

EXTRACT_WORDS = "extract_words"


def extract_words(request: LexiconRequest, chat: BaseChatModel) -> list[ListedWord]:
    """Lists the noun phrases one passage uses, each with its kind.

    Args:
        request: The paragraph text and its heading path.
        chat: The chat model asked once.

    Returns:
        The words in the order the model listed them.

    Raises:
        LexiconLLMError: when the model output does not parse.

    Note:
        The passage is the heading lines and then the paragraph text, one per line, never its
        triples. The error message is fixed and chains the parser error, so model output never
        appears in it.
    """
    user = "\n".join([*request.heading_path, request.text])
    call = FusedCall(
        name=EXTRACT_WORDS,
        system=PROMPTS.system(EXTRACT_WORDS),
        user=user,
        schema=ListedWords,
        max_tokens=LEXICON_MAX_TOKENS,
        max_items=LEXICON_MAX_ITEMS,
    )
    try:
        return fused(chat, call).words
    except OutputParserException as error:
        raise LexiconLLMError("extract_words returned no parseable object") from error


def singular(word: str) -> str:
    """Drops the plural ending of one lowercase English word.

    Args:
        word: A lowercase word.

    Returns:
        The word without its plural ending, or the word itself.

    Note:
        Words ending in "ss", "us" or "is" are singular ("class", "status", "analysis"). Each row
        below is a plural ending, what replaces it, and the shortest word it applies to, so
        "flies" becomes "fly" while "lies" becomes "lie" and "gas" keeps its "s".
    """
    if word.endswith(("ss", "us", "is")):
        return word
    endings = (
        ("ies", "y", 5),
        ("sses", "ss", 5),
        ("ches", "ch", 5),
        ("shes", "sh", 5),
        ("xes", "x", 4),
        ("s", "", 4),
    )
    for plural, single, shortest in endings:
        if len(word) >= shortest and word.endswith(plural):
            return word.removesuffix(plural) + single
    return word


def word_key(text: str) -> str:
    """Normalises a noun phrase into the key that joins its spellings.

    Args:
        text: A noun phrase as written.

    Returns:
        The phrase lowercased, without edge punctuation, leading determiners or articles, with
        its last word singular; empty when nothing is left.

    Note:
        An all-capital acronym of two or more letters followed by "s" ("AOs") loses the "s"
        before lowercasing; other words of three letters or fewer keep theirs ("LOS", "gas").
    """
    determiners = frozenset(
        {
            "the", "a", "an", "this", "these", "those", "that", "such", "its", "their", "all",
            "any", "each", "some", "other", "certain", "various", "many", "most", "several",
        }
    )  # fmt: skip
    articles = frozenset({"the", "a", "an"})
    edge = ".,;:()\"'•—–- "
    acronym_plural = r"[A-Z]{2,}s"
    words = text.strip().strip(edge).split()
    if words and re.fullmatch(acronym_plural, words[-1]):
        words[-1] = words[-1].removesuffix("s")
    lowered = [word.lower() for word in words]
    while lowered and lowered[0] in determiners:
        lowered.pop(0)
    kept = [word for word in lowered if word not in articles]
    if kept:
        kept[-1] = singular(kept[-1])
    return " ".join(kept)


def head_key(word: ListedWord) -> str:
    """Returns the key of a word's head when the head counts, or empty when it does not.

    Args:
        word: One listed word.

    Returns:
        The key of the head; empty when the text is one word, the head is missing, equals the
        text or is not a run of its words, or a preposition stands between the first and the
        last word.

    Note:
        Text and head are compared lowercased and whole-word, so "art" is not inside
        "martial arts". The kind of the word does not matter.
    """
    prepositions = frozenset({"of", "to", "on", "in", "for", "with", "by", "from", "at", "into"})
    words = word.text.lower().split()
    text = " ".join(words)
    head = " ".join((word.head or "").lower().split())
    inside = bool(head) and head != text and f" {head} " in f" {text} "
    if len(words) > 1 and inside and prepositions.isdisjoint(words[1:-1]):
        return word_key(word.head or "")
    return ""


def reduce_words(words: list[SourcedWord]) -> list[LexiconEntry]:
    """Merges the paragraph words of one document into one entry per key.

    Args:
        words: Every listed word of the document, in paragraph order and then list order.

    Returns:
        One entry per non-empty key, in the order each key first appears.

    Note:
        Text is the most frequent spelling and kind the majority, ties going to the earlier
        spelling and to WORD_KIND_ORDER. Head is the most frequent counted head key over all
        occurrences, ties going to the earlier one, linked only when that key is another entry;
        no entry is made for a missing one.
    """
    groups: defaultdict[str, list[SourcedWord]] = defaultdict(list)
    for word in words:
        groups[word_key(word.text)].append(word)
    groups.pop("", None)
    entries = []
    for key, group in groups.items():
        kinds = Counter(word.kind for word in group)
        heads = Counter(head_key(word) for word in group)
        heads.pop("", None)
        top = heads.most_common(1)[0][0] if heads else key
        paragraph_counts = Counter(word.paragraph_id for word in group)
        entries.append(
            LexiconEntry(
                key=key,
                text=Counter(word.text for word in group).most_common(1)[0][0],
                kind=max(WORD_KIND_ORDER, key=kinds.__getitem__),
                occurrences=len(group),
                sources=[
                    WordSource(paragraph_id=paragraph_id, occurrences=count)
                    for paragraph_id, count in paragraph_counts.items()
                ],
                head=top if top in groups and top != key else None,
            )
        )
    return entries


def align_slots(entries: list[LexiconEntry], triples: list[ListedTriple]) -> list[SlotWord]:
    """Pairs each triple subject and object with the entry of the same key.

    Args:
        entries: The lexicon of the document.
        triples: The supported source triples.

    Returns:
        One slot per subject or object whose key is an entry, in triple order, subject first.
    """
    keys = {entry.key for entry in entries}
    slots = []
    for triple in triples:
        sides = [
            SlotWord(triple_id=triple.triple_id, side=SLOT_SUBJECT, key=word_key(triple.subject)),
            SlotWord(triple_id=triple.triple_id, side=SLOT_OBJECT, key=word_key(triple.object)),
        ]
        slots.extend(slot for slot in sides if slot.key in keys)
    return slots


def apply_lexicon(triples: list[ListedTriple], slots: list[SlotText]) -> list[ListedTriple]:
    """Writes each aligned subject and object as the text of its lexicon entry.

    Args:
        triples: The supported source triples.
        slots: The aligned slots of the document, each with its entry's text.

    Returns:
        Copies of the triples in the same order, a side with no slot keeping its text.
    """
    text_of = {(slot.triple_id, slot.side): slot.text for slot in slots}
    return [
        triple.model_copy(
            update={
                "subject": text_of.get((triple.triple_id, SLOT_SUBJECT), triple.subject),
                "object": text_of.get((triple.triple_id, SLOT_OBJECT), triple.object),
            }
        )
        for triple in triples
    ]

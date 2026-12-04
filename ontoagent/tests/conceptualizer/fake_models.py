from fake_chat import ParagraphChat
from langchain_core.embeddings import Embeddings

from conceptualizer.config import NO_SECTION
from conceptualizer.models import (
    AnswerVerdict,
    ClusterKind,
    ClusterKindChoice,
    Definition,
    Definitions,
    ListedWord,
    ListedWords,
    NameChoice,
    NumberedKind,
    NumberedKinds,
    QuestionAnswer,
    TripleChoice,
    TripleKind,
    WordCount,
)

# The model answered with another key than the format asks for.
DRIFTED_CHOICE_OUTPUT = '{"selected": ["t1"]}'


class KeyedChat(ParagraphChat):
    """Answers each call with raw model text queued under the opening of its message."""

    def matches(self, human: str, key: str) -> bool:
        return human.startswith(key)


class WordEmbedder(Embeddings):
    """Returns the vector scripted for each word and records every word list it embeds."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vectors[text]


def keyed_chat(scripts: dict[str, list[str | Exception]]) -> KeyedChat:
    return KeyedChat(messages=iter([]), scripts=scripts)


def question_key(question: str) -> str:
    """The opening the select, answer and judge messages of a CQ with this question share.

    A CQ makes its calls in turn, so one queue under this key answers them in that order.
    """
    return f"Question: {question}\n"


def members_key(members: list[WordCount]) -> str:
    """The whole name choice message for a cluster of these members."""
    listing = "\n".join(f"- {item.word} (x{item.occurrences})" for item in members)
    return f"Members:\n{listing}"


def triples_output(*labels: str) -> str:
    return TripleChoice(triples=list(labels)).model_dump_json()


def answer_output(answer: str | None, *labels: str) -> str:
    """An answer citing the labels; None answers that the triples do not answer the question."""
    return QuestionAnswer(
        answerable=answer is not None, answer=answer, used=list(labels)
    ).model_dump_json()


def verdict_output(*, correct: bool) -> str:
    return AnswerVerdict(correct=correct).model_dump_json()


def supported_answers(answer: str, *labels: str) -> list[str | Exception]:
    """A CQ's queue that chooses the labels, answers citing them and is graded correct."""
    return [triples_output(*labels), answer_output(answer, *labels), verdict_output(correct=True)]


def name_output(choice: NameChoice) -> str:
    return choice.model_dump_json()


def definition_key(heading_path: list[str], text: str) -> str:
    """The opening of the define message for a paragraph with this heading path and text."""
    section = "\n".join(heading_path) or NO_SECTION
    return f"SECTION\n{section}\n---\nPARAGRAPH\n{text}\n---\nTRIPLES\n"


def definitions_output(*texts: str) -> str:
    """A define answer numbering the texts from 1 in the order given."""
    numbered = [Definition(n=number, definition=text) for number, text in enumerate(texts, start=1)]
    return Definitions(definitions=numbered).model_dump_json()


def lexicon_key(heading_path: list[str], text: str) -> str:
    """The whole word list message for a paragraph with this heading path and text."""
    return "\n".join([*heading_path, text])


def words_output(*words: ListedWord) -> str:
    return ListedWords(words=list(words)).model_dump_json()


def kind_key(heading_path: list[str], text: str) -> str:
    """The opening of the kind label message for a paragraph with this heading path and text.

    Note:
        The word list message of the same paragraph is a prefix of this key, so a script holding
        both lists this key first.
    """
    return "\n".join([*heading_path, text]) + "\n\n"


def kinds_output(*kinds: TripleKind) -> str:
    """A kind answer numbering the kinds from 1 in the order given."""
    numbered = [NumberedKind(n=number, kind=kind) for number, kind in enumerate(kinds, start=1)]
    return NumberedKinds(kinds=numbered).model_dump_json()


def cluster_kind_key(pref: str) -> str:
    """The opening of the cluster kind message for a cluster with this pref."""
    return f"Name: {pref}\nWords:\n"


def cluster_kind_output(kind: ClusterKind) -> str:
    return ClusterKindChoice(kind=kind).model_dump_json()

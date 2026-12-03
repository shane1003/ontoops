from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from llm.text import Text, TextOrNone


class ListedTriple(BaseModel):
    triple_id: UUID
    subject: str
    predicate: str
    object: str


class AnnotatedTriple(BaseModel):
    subject: str
    predicate: str
    object: str
    annotation: str


class DefinitionRequest(BaseModel):
    heading_path: list[str]
    text: str
    triples: list[AnnotatedTriple]


class Definition(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)

    number: int = Field(alias="n")
    definition: Text


class Definitions(BaseModel):
    definitions: list[Definition]


class QuestionTriples(BaseModel):
    """A question with the triples the model may use, and no answer."""

    question: str
    triples: list[ListedTriple]


class SupportRequest(BaseModel):
    """One CQ to judge: its question, its gold answer, and its paragraph's triples."""

    question: str
    answer: str
    triples: list[ListedTriple]


class JudgeRequest(BaseModel):
    question: str
    reference: str
    candidate: str


class TripleChoice(BaseModel):
    triples: list[Text]


class QuestionAnswer(BaseModel):
    answerable: bool
    answer: TextOrNone = None
    used: list[Text] = Field(default_factory=list)


class AnswerVerdict(BaseModel):
    correct: bool


class AnsweredQuestion(BaseModel):
    # None when the model could not answer from the triples.
    answer: str | None
    used_ids: list[UUID]


class SupportJudgement(BaseModel):
    chosen_ids: list[UUID]
    answer: str | None
    used_ids: list[UUID]
    correct: bool


class SupportPair(BaseModel):
    model_config = ConfigDict(frozen=True)

    cq_id: UUID
    triple_id: UUID


class DefinedPredicate(BaseModel):
    predicate: str
    definition: str


class WordCount(BaseModel):
    word: str
    occurrences: int


class WordCounts(BaseModel):
    terms: list[WordCount]
    predicates: list[WordCount]


class WordCluster(BaseModel):
    members: list[WordCount]


class GrayPair(BaseModel):
    first_word: str
    second_word: str
    cosine: float


class WordClusters(BaseModel):
    clusters: list[WordCluster]
    gray_pairs: list[GrayPair]


class NameChoice(BaseModel):
    pref: Text
    alter: list[Text]
    hidden: list[Text]


class Renames(BaseModel):
    terms: dict[str, str]
    predicates: dict[str, str]


class MergedTriple(BaseModel):
    subject: str
    predicate: str
    object: str
    source_ids: list[UUID]


class TermNode(BaseModel):
    terms: list[str]
    cq_ids: list[UUID]


class NodeRelation(BaseModel):
    first: int
    second: int
    relation: str
    cq_ids: list[UUID]


class TermStructure(BaseModel):
    nodes: list[TermNode]
    relations: list[NodeRelation]


WordKind = Literal["term", "compound", "noun", "other"]
Slot = Literal["subject", "object"]


class LexiconRequest(BaseModel):
    heading_path: list[str]
    text: str


class ListedWord(BaseModel):
    text: Text
    kind: WordKind
    head: TextOrNone = None


class ListedWords(BaseModel):
    words: list[ListedWord]


class SourcedWord(ListedWord):
    paragraph_id: UUID


class WordSource(BaseModel):
    paragraph_id: UUID
    occurrences: int


class LexiconEntry(BaseModel):
    key: str
    text: str
    kind: WordKind
    occurrences: int
    sources: list[WordSource]
    head: str | None


class SlotWord(BaseModel):
    triple_id: UUID
    side: Slot
    key: str


class SlotText(BaseModel):
    triple_id: UUID
    side: Slot
    text: str


class TermPair(BaseModel):
    child: str
    parent: str


TripleKind = Literal["intensional", "extensional", "other"]
ClusterKind = Literal["class", "individual", "value"]


class KindRequest(BaseModel):
    heading_path: list[str]
    text: str
    triples: list[ListedTriple]


class NumberedKind(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)

    number: int = Field(alias="n")
    kind: TripleKind


class NumberedKinds(BaseModel):
    kinds: list[NumberedKind]


class KindedTriple(ListedTriple):
    kind: TripleKind


class ClusterWord(BaseModel):
    text: str
    # None when the word is no lexicon entry; head is the text of the entry's head entry.
    kind: WordKind | None
    head: str | None


class ConceptCluster(BaseModel):
    cluster_id: UUID
    pref: str
    words: list[ClusterWord]
    triples: list[KindedTriple]


class ClusterJudgement(BaseModel):
    cluster_id: UUID
    # None when a conflict leaves the kind to the cluster kind call; rule then names the conflict.
    kind: ClusterKind | None
    rule: str
    # The kind of the first rule that fired, conflict or not; stored when the kind call fails.
    fallback: ClusterKind


class ClusterKindChoice(BaseModel):
    kind: ClusterKind

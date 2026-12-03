from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from conceptualizer.models import (
    ClusterKind,
    ConceptCluster,
    DefinitionRequest,
    KindRequest,
    LexiconEntry,
    LexiconRequest,
    ListedTriple,
    MergedTriple,
    SlotWord,
    SupportRequest,
    TermPair,
    TermStructure,
    TripleKind,
    WordClusters,
    WordCount,
    WordKind,
)
from tboxcraft.config import DEFAULT_BASE_IRI
from tboxcraft.models import TboxDraft, TboxGraphs, Verification


class ParagraphRow(BaseModel):
    paragraph_id: UUID
    document_id: UUID
    seq: int
    heading_path: list[str]
    pages: list[int]
    text: str


class TripleDraftRow(BaseModel):
    draft_id: UUID
    paragraph_id: UUID
    subject: str
    predicate: str
    object: str
    annotation: str
    created_at: datetime


class TripleReviewRow(BaseModel):
    review_id: UUID
    draft_id: UUID
    reviewer: str
    action: str
    feedback: str
    created_at: datetime


class NewTripleReview(BaseModel):
    draft_id: UUID
    reviewer: str
    action: str
    feedback: str


class TripleProductRow(BaseModel):
    triple_id: UUID
    paragraph_id: UUID
    subject: str
    predicate: str
    object: str
    annotation: str


class UnmappedRow(BaseModel):
    paragraph_id: UUID
    position: int
    span: str


class DocumentRequest(BaseModel):
    document_id: UUID


class TriplesGenerated(BaseModel):
    document_id: UUID
    # Paragraphs mapped by this call, not every paragraph of the document.
    paragraphs: int
    triples: int
    # Model calls of this request that failed after their retries.
    failed: int


class TriplesReviewed(BaseModel):
    document_id: UUID
    # Drafts checked by this call, not every draft of the document.
    accepted: int
    rejected: int
    # Model calls of this request that failed after their retries.
    failed: int


class TriplesPromoted(BaseModel):
    document_id: UUID
    # Products the document holds after this call, so a rerun reports the same number.
    triples: int


class CqProductRow(BaseModel):
    cq_id: UUID
    paragraph_id: UUID
    question: str
    answer: str


class ParagraphTriple(BaseModel):
    triple_id: UUID
    paragraph_id: UUID
    subject: str
    predicate: str
    object: str
    # Concept triples merge several sources and carry no annotation.
    annotation: str = ""

    def listed(self) -> ListedTriple:
        return ListedTriple(
            triple_id=self.triple_id,
            subject=self.subject,
            predicate=self.predicate,
            object=self.object,
        )


class NewSelection(BaseModel):
    round: str
    paragraph_id: UUID
    cq_id: UUID
    chosen_ids: list[UUID]
    answer: str | None
    used_ids: list[UUID]
    correct: bool


class SelectionRow(BaseModel):
    selection_id: UUID
    round: str
    paragraph_id: UUID
    cq_id: UUID
    chosen_ids: list[UUID]
    answer: str | None
    used_ids: list[UUID]
    correct: bool
    created_at: datetime


class SelectionPlan(BaseModel):
    document_id: UUID
    round: str
    cqs: list[CqProductRow]
    triples: list[ParagraphTriple]


class CqSelectionJob(BaseModel):
    round: str
    paragraph_id: UUID
    cq_id: UUID
    request: SupportRequest


class ClusterBatch(BaseModel):
    document_id: UUID
    terms: WordClusters
    predicates: WordClusters


class ClusterMemberRow(BaseModel):
    cluster_id: UUID
    kind: str
    word: str
    occurrences: int


class StoredCluster(BaseModel):
    cluster_id: UUID
    kind: str
    members: list[WordCount]


class GrayPairRow(BaseModel):
    kind: str
    first_word: str
    second_word: str
    cosine: float


class ClusterName(BaseModel):
    cluster_id: UUID
    pref: str
    alter: list[str]
    hidden: list[str]


class ConceptTripleBatch(BaseModel):
    document_id: UUID
    triples: list[MergedTriple]


class ConceptSourceRow(BaseModel):
    concept_triple_id: UUID
    triple_id: UUID


class TripleDefinition(BaseModel):
    triple_id: UUID
    definition: str


class DefinitionJob(BaseModel):
    triple_ids: list[UUID]
    request: DefinitionRequest


class StructureBatch(BaseModel):
    document_id: UUID
    structure: TermStructure


class NodeRow(BaseModel):
    node_id: UUID
    terms: list[str]
    cq_ids: list[UUID]


class NodeRelationRow(BaseModel):
    first_node_id: UUID
    second_node_id: UUID
    relation: str
    cq_ids: list[UUID]


class SupportJudged(BaseModel):
    document_id: UUID
    # CQs judged by this request, each with up to three model calls; a rerun after a complete run
    # judges none.
    calls: int
    # CQs of this request whose model calls failed after their retries.
    failed: int
    # CQs and triples supported after this request, so a rerun reports the same numbers.
    cqs: int
    triples: int


class WordsClustered(BaseModel):
    document_id: UUID
    # Define calls made by this request; a rerun after a complete run makes none.
    calls: int
    # Model calls of this request that failed after their retries.
    failed: int
    # Stored clusters per kind and gray pairs, so a rerun reports the same numbers.
    terms: int
    predicates: int
    gray_pairs: int


class NamesChosen(BaseModel):
    document_id: UUID
    # Name choice calls made by this request.
    calls: int
    # Model calls of this request that failed after their retries.
    failed: int
    # Concept triples the document holds after this request.
    concept_triples: int


class StructureBuilt(BaseModel):
    document_id: UUID
    nodes: int
    contains: int
    shares: int
    kind_of: int


class LexiconPlan(BaseModel):
    paragraphs: list[ParagraphRow]
    supported: list[ParagraphTriple]
    worded: set[UUID]


class LexiconJob(BaseModel):
    paragraph_id: UUID
    request: LexiconRequest


class LexiconBatch(BaseModel):
    document_id: UUID
    entries: list[LexiconEntry]
    slots: list[SlotWord]


class WordRow(BaseModel):
    word_id: UUID
    key: str
    text: str
    kind: str
    occurrences: int
    head_word_id: UUID | None


class LexiconBuilt(BaseModel):
    document_id: UUID
    calls: int
    # Model calls of this request that failed after their retries.
    failed: int
    words: int
    terms: int
    aligned_slots: int


class KindJob(BaseModel):
    triple_ids: list[UUID]
    request: KindRequest


class TripleKindRow(BaseModel):
    triple_id: UUID
    kind: TripleKind


class KindsLabeled(BaseModel):
    document_id: UUID
    # Label calls made by this request; a rerun after a complete run makes none.
    calls: int
    # Model calls of this request that failed after their retries.
    failed: int
    # Labeled triples per kind after this request, so a rerun reports the same numbers.
    labeled: int
    intensional: int
    extensional: int
    other: int


class ClusterWordRow(BaseModel):
    cluster_id: UUID
    word: str
    # None when the member is no lexicon entry's text; head is the text of its head entry.
    kind: WordKind | None
    head: str | None


class ConceptKindRow(BaseModel):
    """One concept triple with the kind of one of its sources."""

    concept_triple_id: UUID
    subject: str
    predicate: str
    object: str
    kind: TripleKind


class ClassifyPlan(BaseModel):
    words: list[ClusterWordRow]
    names: list[ClusterName]
    triples: list[ConceptKindRow]


class ClusterKindJob(BaseModel):
    cluster: ConceptCluster
    conflict: str
    # The fired rule's kind, stored when the kind call fails.
    fallback: ClusterKind


class ClusterKindRow(BaseModel):
    cluster_id: UUID
    kind: ClusterKind
    decided_by: str
    rule: str


class ClustersClassified(BaseModel):
    document_id: UUID
    # Cluster kind calls made by this request; a rerun after a complete run makes none.
    calls: int
    # Model calls of this request that failed after their retries.
    failed: int
    # Stored cluster kinds after this request, so a rerun reports the same numbers.
    classes: int
    individuals: int
    values: int
    # Rule-decided clusters per rule name.
    by_rule: dict[str, int]
    llm_decided: int


class TboxPlan(BaseModel):
    clusters: list[StoredCluster]
    names: list[ClusterName]
    kinds: list[ClusterKindRow]
    # One row per concept triple and paragraph, as concept_triples lists them.
    triples: list[ParagraphTriple]
    sources: list[ConceptSourceRow]
    definitions: list[TripleDefinition]
    # Kind compound and head entry texts, not yet renamed to prefs.
    kind_pairs: list[TermPair]


class TboxDraftBatch(BaseModel):
    document_id: UUID
    draft: TboxDraft


class EntityParagraph(BaseModel):
    entity_id: UUID
    paragraph_id: UUID


class TboxDrafted(BaseModel):
    document_id: UUID
    # Stored draft rows after this request, so a rerun reports the same numbers.
    entities: int
    properties: int
    edges: int
    # Concept triples whose subject is a value, which give no edge.
    value_subject_triples: int


class TboxRequest(BaseModel):
    document_id: UUID
    # Every IRI of the output is this prefix and an id, so it ends where the id starts.
    base_iri: str = Field(default=DEFAULT_BASE_IRI, pattern=r"^https?://[^\s<>\"{}|\\^`]+[/#]$")


class VerificationBatch(BaseModel):
    document_id: UUID
    verification: Verification


class VerificationRow(BaseModel):
    verification_id: UUID
    passed: bool


class TboxVerified(BaseModel):
    document_id: UUID
    passed: bool
    syntax_ok: bool
    punning_ok: bool
    # None when the reasoner was skipped, failed, or not reached.
    consistent: bool | None
    # OOPS! pitfalls found; they never fail the verification.
    pitfalls: int


class SnapshotBatch(BaseModel):
    document_id: UUID
    base_iri: str
    graphs: TboxGraphs


class TboxPromoted(BaseModel):
    document_id: UUID
    snapshot_id: UUID
    entities: int
    properties: int
    edges: int

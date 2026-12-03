from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from conceptualizer.models import ClusterKind, MergedTriple, TermPair, TermStructure

EntityKind = Literal["class", "individual"]
PropertyType = Literal["object", "datatype"]
EdgeRelation = Literal["asserts", "subclass_of"]


class TermConcept(BaseModel):
    cluster_id: UUID
    pref: str
    alter: list[str]
    hidden: list[str]
    kind: ClusterKind


class PredicateConcept(BaseModel):
    cluster_id: UUID
    pref: str
    alter: list[str]
    hidden: list[str]
    # Empty when no source triple of the predicate has a definition.
    definition: str


class DraftInput(BaseModel):
    terms: list[TermConcept]
    predicates: list[PredicateConcept]
    # Concept triples, each once, named by cluster prefs and carrying its product triple ids.
    triples: list[MergedTriple]
    # Kind compound and head prefs.
    kind_pairs: list[TermPair]


class DraftEntity(BaseModel):
    entity_id: UUID
    cluster_id: UUID
    kind: EntityKind
    pref: str
    alter: list[str]
    hidden: list[str]
    source_ids: list[UUID]


class DraftProperty(BaseModel):
    property_id: UUID
    cluster_id: UUID
    property_type: PropertyType
    pref: str
    alter: list[str]
    hidden: list[str]
    definition: str
    source_ids: list[UUID]


class DraftEdge(BaseModel):
    edge_id: UUID
    relation: EdgeRelation
    subject_entity_id: UUID
    # None for subclass_of.
    property_id: UUID | None
    # Exactly one of the two objects is set; object_text is the pref of a value cluster.
    object_entity_id: UUID | None
    object_text: str | None
    source_ids: list[UUID]


class TboxDraft(BaseModel):
    entities: list[DraftEntity]
    properties: list[DraftProperty]
    edges: list[DraftEdge]


class DraftResult(BaseModel):
    draft: TboxDraft
    # Concept triples left out because their subject cluster is a value.
    value_subject_triples: int


class GraphSource(BaseModel):
    document_id: UUID
    base_iri: str
    draft: TboxDraft
    paragraph_of: dict[UUID, UUID]
    # Paragraphs of the lexicon entries of each entity's cluster words, by entity id.
    word_paragraphs: dict[UUID, list[UUID]]
    cq_paragraphs: dict[UUID, UUID]
    structure: TermStructure


class TboxGraphs(BaseModel):
    tbox_ttl: str
    abox_ttl: str
    prov_ttl: str
    derived_ttl: str


class VerifyTools(BaseModel):
    # Empty when no HermiT service is configured.
    hermit_endpoint: str
    # Empty when no OOPS! service is configured.
    oops_endpoint: str


class ReasonerResult(BaseModel):
    # None when the reasoner did not finish.
    consistent: bool | None
    # True when no HermiT endpoint is configured, so the reasoner was never asked.
    skipped: bool
    note: str


class HermitAnswer(BaseModel):
    consistent: bool


class Pitfall(BaseModel):
    code: str
    name: str
    severity: str
    affected: int | None


class OopsResult(BaseModel):
    pitfalls: list[Pitfall]
    # Why no scan result exists: no endpoint configured, or the request or its parse failed.
    note: str


class VerificationReport(BaseModel):
    syntax_error: str
    punned: list[str]
    reasoner_note: str
    oops_note: str
    pitfalls: list[Pitfall]


class Verification(BaseModel):
    passed: bool
    syntax_ok: bool
    punning_ok: bool
    # None when the reasoner was skipped, failed, or not reached.
    consistent: bool | None
    report: VerificationReport

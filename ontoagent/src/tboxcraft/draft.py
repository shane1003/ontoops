import uuid
from collections import defaultdict
from uuid import UUID

from conceptualizer.config import CLUSTER_CLASS, CLUSTER_VALUE
from conceptualizer.models import TermPair
from tboxcraft.config import (
    PROPERTY_DATATYPE,
    PROPERTY_OBJECT,
    RELATION_ASSERTS,
    RELATION_SUBCLASS_OF,
)
from tboxcraft.models import (
    DraftEdge,
    DraftEntity,
    DraftInput,
    DraftProperty,
    DraftResult,
    PropertyType,
    TboxDraft,
)


def draft_entities(source: DraftInput) -> list[DraftEntity]:
    """Makes one entity per class or individual term cluster.

    Returns:
        Entities in term order, each with the product triples of every concept triple naming its
        pref as subject or object.
    """
    entity_of = {
        term.pref: DraftEntity(
            entity_id=uuid.uuid4(),
            cluster_id=term.cluster_id,
            kind=term.kind,
            pref=term.pref,
            alter=term.alter,
            hidden=term.hidden,
            source_ids=[],
        )
        for term in source.terms
        if term.kind != CLUSTER_VALUE
    }
    for triple in source.triples:
        named = {triple.subject, triple.object} & entity_of.keys()
        for pref in named:
            entity_of[pref].source_ids.extend(triple.source_ids)
    return list(entity_of.values())


def draft_properties(source: DraftInput, entity_prefs: set[str]) -> list[DraftProperty]:
    """Makes one property per predicate cluster and type of object its edges have.

    Args:
        source: The predicate clusters and the concept triples.
        entity_prefs: The prefs of the entities, which alone can be an edge's subject or object.

    Returns:
        An object property when some edge's object is an entity and a datatype property when some
        edge's object is text, both when both; a predicate with no edge is one object property.
        Each carries the product triples of its edges, or of all its triples when it has none.
    """
    used: dict[str, dict[PropertyType, list[UUID]]] = defaultdict(dict)
    every: dict[str, list[UUID]] = defaultdict(list)
    for triple in source.triples:
        every[triple.predicate].extend(triple.source_ids)
        if triple.subject in entity_prefs:
            kind = PROPERTY_OBJECT if triple.object in entity_prefs else PROPERTY_DATATYPE
            used[triple.predicate].setdefault(kind, []).extend(triple.source_ids)
    properties = []
    for predicate in source.predicates:
        types = used[predicate.pref] or {PROPERTY_OBJECT: every[predicate.pref]}
        properties.extend(
            DraftProperty(
                property_id=uuid.uuid4(),
                cluster_id=predicate.cluster_id,
                property_type=property_type,
                pref=predicate.pref,
                alter=predicate.alter,
                hidden=predicate.hidden,
                definition=predicate.definition,
                source_ids=source_ids,
            )
            for property_type, source_ids in types.items()
        )
    return properties


def subclass_edges(pairs: list[TermPair], entities: list[DraftEntity]) -> list[DraftEdge]:
    """Turns kind compound and head pairs between two different class entities into edges.

    Returns:
        One subclass_of edge per distinct (child, parent) in pair order, with no sources.
    """
    class_of = {entity.pref: entity for entity in entities if entity.kind == CLUSTER_CLASS}
    links: dict[tuple[UUID, UUID], None] = {}
    for pair in pairs:
        child = class_of.get(pair.child)
        parent = class_of.get(pair.parent)
        if child and parent and child != parent:
            links[child.entity_id, parent.entity_id] = None
    return [
        DraftEdge(
            edge_id=uuid.uuid4(),
            relation=RELATION_SUBCLASS_OF,
            subject_entity_id=child_id,
            property_id=None,
            object_entity_id=parent_id,
            object_text=None,
            source_ids=[],
        )
        for child_id, parent_id in links
    ]


def draft_tbox(source: DraftInput) -> DraftResult:
    """Drafts the entities, properties and edges of one document from its concepts.

    Returns:
        The draft and the number of concept triples left out because their subject is a value.

    Note:
        Every concept triple side is the pref of a term cluster and every predicate the pref of a
        predicate cluster, since concept-prefer renamed each word to its cluster's pref. An edge
        takes the property of its predicate whose type matches its object.
    """
    entities = draft_entities(source)
    entity_of = {entity.pref: entity for entity in entities}
    properties = draft_properties(source, set(entity_of))
    property_of = {(item.pref, item.property_type): item.property_id for item in properties}
    edges = []
    for triple in source.triples:
        subject = entity_of.get(triple.subject)
        if subject is None:
            continue
        target = entity_of.get(triple.object)
        property_type = PROPERTY_OBJECT if target else PROPERTY_DATATYPE
        edges.append(
            DraftEdge(
                edge_id=uuid.uuid4(),
                relation=RELATION_ASSERTS,
                subject_entity_id=subject.entity_id,
                property_id=property_of[triple.predicate, property_type],
                object_entity_id=target.entity_id if target else None,
                object_text=None if target else triple.object,
                source_ids=triple.source_ids,
            )
        )
    edges.extend(subclass_edges(source.kind_pairs, entities))
    asserted = sum(edge.relation == RELATION_ASSERTS for edge in edges)
    return DraftResult(
        draft=TboxDraft(entities=entities, properties=properties, edges=edges),
        value_subject_triples=len(source.triples) - asserted,
    )

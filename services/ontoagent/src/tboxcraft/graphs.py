import itertools
from uuid import UUID

from rdflib import OWL, PROV, RDF, RDFS, SKOS, Graph, Literal, Namespace, URIRef

from conceptualizer.config import CLUSTER_CLASS, RELATION_CONTAINS, RELATION_SHARES
from tboxcraft.config import ONTOOPS_NAMESPACE, PROPERTY_OBJECT, RELATION_SUBCLASS_OF
from tboxcraft.models import (
    DraftEdge,
    DraftEntity,
    DraftProperty,
    GraphSource,
    TboxGraphs,
)


def new_graph(base_iri: str) -> Graph:
    """An empty graph with the prefixes every output uses, od standing for the base IRI."""
    graph = Graph()
    graph.bind("od", Namespace(base_iri))
    graph.bind("skos", SKOS)
    graph.bind("prov", PROV)
    graph.bind("ontoops", Namespace(ONTOOPS_NAMESPACE))
    return graph


def label_graph(item: DraftEntity | DraftProperty, iri: URIRef) -> Graph:
    """States the pref, alter and hidden names of one entity or property as SKOS labels."""
    graph = Graph()
    graph.add((iri, SKOS.prefLabel, Literal(item.pref)))
    for alter in item.alter:
        graph.add((iri, SKOS.altLabel, Literal(alter)))
    for hidden in item.hidden:
        graph.add((iri, SKOS.hiddenLabel, Literal(hidden)))
    return graph


def edge_predicate(edge: DraftEdge, base_iri: str) -> URIRef:
    if edge.relation == RELATION_SUBCLASS_OF:
        return RDFS.subClassOf
    return URIRef(f"{base_iri}{edge.property_id}")


def edge_object(edge: DraftEdge, base_iri: str) -> URIRef | Literal:
    if edge.object_entity_id:
        return URIRef(f"{base_iri}{edge.object_entity_id}")
    return Literal(edge.object_text)


def edge_graph(edges: list[DraftEdge], base_iri: str) -> Graph:
    """States each edge as one plain RDF triple."""
    graph = Graph()
    for edge in edges:
        subject = URIRef(f"{base_iri}{edge.subject_entity_id}")
        graph.add((subject, edge_predicate(edge, base_iri), edge_object(edge, base_iri)))
    return graph


def tbox_graph(source: GraphSource) -> Graph:
    """States the classes, every property, and the edges whose subject is a class."""
    base = source.base_iri
    draft = source.draft
    graph = new_graph(base)
    classes = [entity for entity in draft.entities if entity.kind == CLUSTER_CLASS]
    for entity in classes:
        iri = URIRef(f"{base}{entity.entity_id}")
        graph.add((iri, RDF.type, OWL.Class))
        graph += label_graph(entity, iri)
    for item in draft.properties:
        iri = URIRef(f"{base}{item.property_id}")
        is_object = item.property_type == PROPERTY_OBJECT
        graph.add((iri, RDF.type, OWL.ObjectProperty if is_object else OWL.DatatypeProperty))
        graph += label_graph(item, iri)
        if item.definition:
            graph.add((iri, SKOS.definition, Literal(item.definition)))
    class_ids = {entity.entity_id for entity in classes}
    graph += edge_graph([edge for edge in draft.edges if edge.subject_entity_id in class_ids], base)
    return graph


def abox_graph(source: GraphSource) -> Graph:
    """States the individuals and the edges whose subject is an individual."""
    base = source.base_iri
    draft = source.draft
    graph = new_graph(base)
    individuals = [entity for entity in draft.entities if entity.kind != CLUSTER_CLASS]
    for entity in individuals:
        iri = URIRef(f"{base}{entity.entity_id}")
        graph.add((iri, RDF.type, OWL.NamedIndividual))
        graph += label_graph(entity, iri)
    individual_ids = {entity.entity_id for entity in individuals}
    graph += edge_graph(
        [edge for edge in draft.edges if edge.subject_entity_id in individual_ids], base
    )
    return graph


def quoted_paragraphs(source: GraphSource) -> dict[UUID, set[UUID]]:
    """Maps each entity, property and edge id to the paragraphs it is quoted from.

    Returns:
        The paragraphs of each item's product triples, and for an entity also those of its
        cluster's lexicon entries.
    """
    draft = source.draft
    sourced = [
        *((entity.entity_id, entity.source_ids) for entity in draft.entities),
        *((item.property_id, item.source_ids) for item in draft.properties),
        *((edge.edge_id, edge.source_ids) for edge in draft.edges),
    ]
    paragraphs: dict[UUID, set[UUID]] = {}
    for item_id, source_ids in sourced:
        paragraphs[item_id] = {source.paragraph_of[source_id] for source_id in source_ids}
        paragraphs[item_id].update(source.word_paragraphs.get(item_id, []))
    return paragraphs


def prov_graph(source: GraphSource) -> Graph:
    """States where every entity, property and edge comes from, in PROV-O.

    Returns:
        The three ontoops classes declared under prov:Entity, then each item derived from the
        document and quoted from each of its paragraphs, each CQ derived from its paragraph, and
        each edge as an rdf:Statement of its triple so the statement itself carries the links.
    """
    base = source.base_iri
    ontoops = Namespace(ONTOOPS_NAMESPACE)
    graph = new_graph(base)
    for vocabulary in (ontoops.Document, ontoops.Paragraph, ontoops.CQ):
        graph.add((vocabulary, RDF.type, OWL.Class))
        graph.add((vocabulary, RDFS.subClassOf, PROV.Entity))
    document = URIRef(f"{base}{source.document_id}")
    graph.add((document, RDF.type, ontoops.Document))
    for item_id, paragraph_ids in quoted_paragraphs(source).items():
        iri = URIRef(f"{base}{item_id}")
        graph.add((iri, PROV.wasDerivedFrom, document))
        for paragraph_id in paragraph_ids:
            paragraph = URIRef(f"{base}{paragraph_id}")
            graph.add((paragraph, RDF.type, ontoops.Paragraph))
            graph.add((iri, PROV.wasQuotedFrom, paragraph))
    for cq_id, paragraph_id in source.cq_paragraphs.items():
        cq = URIRef(f"{base}{cq_id}")
        paragraph = URIRef(f"{base}{paragraph_id}")
        graph.add((cq, RDF.type, ontoops.CQ))
        graph.add((paragraph, RDF.type, ontoops.Paragraph))
        graph.add((cq, PROV.wasDerivedFrom, paragraph))
    for edge in source.draft.edges:
        statement = URIRef(f"{base}{edge.edge_id}")
        graph.add((statement, RDF.type, RDF.Statement))
        graph.add((statement, RDF.subject, URIRef(f"{base}{edge.subject_entity_id}")))
        graph.add((statement, RDF.predicate, edge_predicate(edge, base)))
        graph.add((statement, RDF.object, edge_object(edge, base)))
    return graph


def derived_graph(source: GraphSource) -> Graph:
    """States the relations derived from the CQs each entity's term helps answer.

    Returns:
        The three ontoops annotation properties, then each entity answering each CQ of its term,
        each entity broad to every entity whose CQs strictly include its own, and each pair of
        entities whose CQs meet without inclusion friend to each other both ways.

    Note:
        A term that names no entity, a value, is left out.
    """
    base = source.base_iri
    ontoops = Namespace(ONTOOPS_NAMESPACE)
    graph = new_graph(base)
    for vocabulary in (ontoops.answer, ontoops.broad, ontoops.friend):
        graph.add((vocabulary, RDF.type, OWL.AnnotationProperty))
    entity_of = {
        entity.pref: URIRef(f"{base}{entity.entity_id}") for entity in source.draft.entities
    }
    nodes = [
        [entity_of[term] for term in node.terms if term in entity_of]
        for node in source.structure.nodes
    ]
    for entities, node in zip(nodes, source.structure.nodes, strict=True):
        graph += [
            (entity, ontoops.answer, URIRef(f"{base}{cq_id}"))
            for entity, cq_id in itertools.product(entities, node.cq_ids)
        ]
    for relation in source.structure.relations:
        # contains names the broader node first; friend holds both ways.
        pairs = list(itertools.product(nodes[relation.first], nodes[relation.second]))
        if relation.relation == RELATION_CONTAINS:
            graph += [(narrower, ontoops.broad, broader) for broader, narrower in pairs]
        elif relation.relation == RELATION_SHARES:
            graph += [(one, ontoops.friend, other) for one, other in pairs]
            graph += [(other, ontoops.friend, one) for one, other in pairs]
    return graph


def render_graphs(source: GraphSource) -> TboxGraphs:
    """Renders a document's draft as TBox, ABox, provenance and derived Turtle."""
    return TboxGraphs(
        tbox_ttl=tbox_graph(source).serialize(format="turtle"),
        abox_ttl=abox_graph(source).serialize(format="turtle"),
        prov_ttl=prov_graph(source).serialize(format="turtle"),
        derived_ttl=derived_graph(source).serialize(format="turtle"),
    )

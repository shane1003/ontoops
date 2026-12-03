from uuid import UUID

from rdflib import OWL, PROV, RDF, RDFS, SKOS, Graph, Literal, URIRef
from tbox_samples import (
    CONVOY,
    DOCUMENT_ID,
    GUIDE_PARAGRAPH,
    REQUIRE,
    REQUIRES_ROAD,
    ROAD,
    ROUTE_CQ,
    ROUTE_PARAGRAPH,
    SAMPLE,
    TRAVEL_CQ,
    TRAVEL_DATATYPE,
    TRAVEL_DEFINITION,
    TRAVEL_OBJECT,
    TRAVELS_DISTANCE,
    TRAVELS_ROAD,
    VEHICLE,
    WHEEL_CQ,
    WHEELED,
    WHEELED_IS_VEHICLE,
    iri,
)

from tboxcraft.graphs import render_graphs

ONTOOPS = "http://ontoops.local/ns/"


def turtle(text: str) -> Graph:
    return Graph().parse(data=text, format="turtle")


def node(item_id: UUID) -> URIRef:
    return URIRef(iri(item_id))


def test_tbox_states_classes_properties_and_class_subject_edges() -> None:
    tbox = turtle(render_graphs(SAMPLE).tbox_ttl)
    expected = [
        (node(WHEELED.entity_id), RDF.type, OWL.Class),
        (node(ROAD.entity_id), SKOS.prefLabel, Literal("road")),
        (node(ROAD.entity_id), SKOS.altLabel, Literal("route")),
        (node(ROAD.entity_id), SKOS.hiddenLabel, Literal("roads")),
        (node(REQUIRE.property_id), RDF.type, OWL.ObjectProperty),
        (node(TRAVEL_OBJECT.property_id), RDF.type, OWL.ObjectProperty),
        (node(TRAVEL_DATATYPE.property_id), RDF.type, OWL.DatatypeProperty),
        (node(TRAVEL_DATATYPE.property_id), SKOS.prefLabel, Literal("travel")),
        (node(TRAVEL_DATATYPE.property_id), SKOS.definition, Literal(TRAVEL_DEFINITION)),
        (node(WHEELED.entity_id), node(REQUIRE.property_id), node(ROAD.entity_id)),
        (node(WHEELED.entity_id), RDFS.subClassOf, node(VEHICLE.entity_id)),
    ]
    missing = [triple for triple in expected if triple not in tbox]
    assert missing == [], f"tbox lacks {missing}"
    individuals = list(tbox.subjects(RDF.type, OWL.NamedIndividual))
    assert individuals == [], f"tbox holds individuals {individuals}"
    assert (node(CONVOY.entity_id), None, None) not in tbox, "tbox holds an individual's edge"


def test_tbox_states_no_definition_for_a_property_without_one() -> None:
    tbox = turtle(render_graphs(SAMPLE).tbox_ttl)
    definitions = list(tbox.objects(node(REQUIRE.property_id), SKOS.definition))
    assert definitions == [], f"require has definitions {definitions}"


def test_abox_states_individuals_and_their_edges() -> None:
    abox = turtle(render_graphs(SAMPLE).abox_ttl)
    convoy = node(CONVOY.entity_id)
    expected = {
        (convoy, RDF.type, OWL.NamedIndividual),
        (convoy, SKOS.prefLabel, Literal("Convoy Alpha")),
        (convoy, node(TRAVEL_OBJECT.property_id), node(ROAD.entity_id)),
        (convoy, node(TRAVEL_DATATYPE.property_id), Literal("two kilometers")),
    }
    assert set(abox) == expected, f"abox was {set(abox)}"


def test_every_drafted_iri_is_the_base_iri_and_a_uuid() -> None:
    graphs = render_graphs(SAMPLE)
    subjects = set(turtle(graphs.tbox_ttl).subjects()) | set(turtle(graphs.abox_ttl).subjects())
    ids = sorted(str(subject).removeprefix(SAMPLE.base_iri) for subject in subjects)
    expected = sorted(
        str(item_id)
        for item_id in [
            WHEELED.entity_id,
            VEHICLE.entity_id,
            ROAD.entity_id,
            CONVOY.entity_id,
            REQUIRE.property_id,
            TRAVEL_OBJECT.property_id,
            TRAVEL_DATATYPE.property_id,
        ]
    )
    assert ids == expected, f"subjects were {ids}"


def test_prov_quotes_each_item_from_its_paragraphs_under_the_document() -> None:
    prov = turtle(render_graphs(SAMPLE).prov_ttl)
    document = node(DOCUMENT_ID)
    quoted = {
        item: set(prov.objects(node(item), PROV.wasQuotedFrom))
        for item in [ROAD.entity_id, VEHICLE.entity_id, REQUIRE.property_id, TRAVELS_ROAD.edge_id]
    }
    expected = {
        ROAD.entity_id: {node(GUIDE_PARAGRAPH), node(ROUTE_PARAGRAPH)},
        VEHICLE.entity_id: {node(GUIDE_PARAGRAPH)},
        REQUIRE.property_id: {node(GUIDE_PARAGRAPH)},
        TRAVELS_ROAD.edge_id: {node(ROUTE_PARAGRAPH)},
    }
    assert quoted == expected, f"quoted were {quoted}"
    draft = SAMPLE.draft
    items = [
        *(entity.entity_id for entity in draft.entities),
        *(item.property_id for item in draft.properties),
        *(edge.edge_id for edge in draft.edges),
    ]
    derived = set(prov.subjects(PROV.wasDerivedFrom, document))
    assert derived == {node(item) for item in items}, f"derived were {derived}"
    types = {
        (document, RDF.type, URIRef(f"{ONTOOPS}Document")),
        (node(GUIDE_PARAGRAPH), RDF.type, URIRef(f"{ONTOOPS}Paragraph")),
        (URIRef(f"{ONTOOPS}Document"), RDF.type, OWL.Class),
        (URIRef(f"{ONTOOPS}Document"), RDFS.subClassOf, PROV.Entity),
        (URIRef(f"{ONTOOPS}Paragraph"), RDF.type, OWL.Class),
        (URIRef(f"{ONTOOPS}Paragraph"), RDFS.subClassOf, PROV.Entity),
        (URIRef(f"{ONTOOPS}CQ"), RDF.type, OWL.Class),
        (URIRef(f"{ONTOOPS}CQ"), RDFS.subClassOf, PROV.Entity),
        (node(ROUTE_CQ), RDF.type, URIRef(f"{ONTOOPS}CQ")),
        (node(ROUTE_CQ), PROV.wasDerivedFrom, node(GUIDE_PARAGRAPH)),
        (node(WHEEL_CQ), PROV.wasDerivedFrom, node(ROUTE_PARAGRAPH)),
    }
    assert types <= set(prov), (
        "document, paragraph or CQ is untyped or the vocabulary is undeclared"
    )


def test_prov_reifies_each_edge_as_a_statement() -> None:
    prov = turtle(render_graphs(SAMPLE).prov_ttl)
    statements = [
        (REQUIRES_ROAD, node(REQUIRE.property_id), node(ROAD.entity_id)),
        (TRAVELS_DISTANCE, node(TRAVEL_DATATYPE.property_id), Literal("two kilometers")),
        (WHEELED_IS_VEHICLE, RDFS.subClassOf, node(VEHICLE.entity_id)),
    ]
    for edge, predicate, target in statements:
        statement = node(edge.edge_id)
        expected = {
            (statement, RDF.type, RDF.Statement),
            (statement, RDF.subject, node(edge.subject_entity_id)),
            (statement, RDF.predicate, predicate),
            (statement, RDF.object, target),
        }
        assert expected <= set(prov), f"edge {edge.edge_id} is not reified"


def test_derived_relates_entities_through_the_cqs_their_terms_answer() -> None:
    derived = turtle(render_graphs(SAMPLE).derived_ttl)
    answer, broad, friend = (URIRef(f"{ONTOOPS}{name}") for name in ("answer", "broad", "friend"))
    road, convoy, wheeled = (node(item.entity_id) for item in (ROAD, CONVOY, WHEELED))
    expected = {
        (road, answer, node(ROUTE_CQ)),
        (road, answer, node(TRAVEL_CQ)),
        (convoy, answer, node(TRAVEL_CQ)),
        (wheeled, answer, node(ROUTE_CQ)),
        (wheeled, answer, node(WHEEL_CQ)),
        (convoy, broad, road),
        (road, friend, wheeled),
        (wheeled, friend, road),
    }
    relations = {triple for triple in derived if triple[1] in (answer, broad, friend)}
    assert relations == expected, (
        f"relations were {relations - expected} over, {expected - relations} short"
    )
    declared = set(derived.subjects(RDF.type, OWL.AnnotationProperty))
    assert declared == {answer, broad, friend}, f"declared were {declared}"


def test_render_graphs_uses_the_given_base_iri() -> None:
    base = "https://example.org/fleet#"
    graphs = render_graphs(SAMPLE.model_copy(update={"base_iri": base}))
    tbox = turtle(graphs.tbox_ttl)
    assert (URIRef(f"{base}{WHEELED.entity_id}"), RDF.type, OWL.Class) in tbox, "base unused"
    texts = graphs.tbox_ttl + graphs.abox_ttl + graphs.prov_ttl + graphs.derived_ttl
    assert SAMPLE.base_iri not in texts, "the default base IRI leaked"

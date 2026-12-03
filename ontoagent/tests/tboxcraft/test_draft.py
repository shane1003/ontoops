import uuid

from conceptualizer.models import MergedTriple, TermPair
from tboxcraft.draft import draft_entities, draft_properties, draft_tbox, subclass_edges
from tboxcraft.models import DraftEntity, DraftInput, PredicateConcept, TermConcept

WHEELED_ID = uuid.uuid4()
VEHICLE_ID = uuid.uuid4()
CONVOY_ID = uuid.uuid4()
ROAD_ID = uuid.uuid4()
DISTANCE_ID = uuid.uuid4()
MINIMUM_ID = uuid.uuid4()
REQUIRE_SOURCE = uuid.uuid4()
TRAVEL_ROAD_SOURCE = uuid.uuid4()
TRAVEL_DISTANCE_SOURCE = uuid.uuid4()
EXCEED_SOURCE = uuid.uuid4()
TERMS = [
    TermConcept(cluster_id=WHEELED_ID, pref="wheeled vehicle", alter=[], hidden=[], kind="class"),
    TermConcept(cluster_id=VEHICLE_ID, pref="vehicle", alter=[], hidden=[], kind="class"),
    TermConcept(cluster_id=CONVOY_ID, pref="Convoy Alpha", alter=[], hidden=[], kind="individual"),
    TermConcept(cluster_id=ROAD_ID, pref="road", alter=["route"], hidden=["roads"], kind="class"),
    TermConcept(cluster_id=DISTANCE_ID, pref="two kilometers", alter=[], hidden=[], kind="value"),
    TermConcept(cluster_id=MINIMUM_ID, pref="minimum distance", alter=[], hidden=[], kind="value"),
]
REQUIRE = PredicateConcept(
    cluster_id=uuid.uuid4(), pref="require", alter=[], hidden=[], definition=""
)
TRAVEL = PredicateConcept(
    cluster_id=uuid.uuid4(),
    pref="travel",
    alter=["move"],
    hidden=["travels"],
    definition="The subject moves along or over the object.",
)
EXCEED = PredicateConcept(
    cluster_id=uuid.uuid4(), pref="exceed", alter=[], hidden=[], definition=""
)
REQUIRES_ROAD = MergedTriple(
    subject="wheeled vehicle", predicate="require", object="road", source_ids=[REQUIRE_SOURCE]
)
TRAVELS_ROAD = MergedTriple(
    subject="Convoy Alpha", predicate="travel", object="road", source_ids=[TRAVEL_ROAD_SOURCE]
)
TRAVELS_DISTANCE = MergedTriple(
    subject="Convoy Alpha",
    predicate="travel",
    object="two kilometers",
    source_ids=[TRAVEL_DISTANCE_SOURCE],
)
# A value subject: the triple gives no edge, and exceed is left with no edge at all.
DISTANCE_EXCEEDS = MergedTriple(
    subject="two kilometers",
    predicate="exceed",
    object="minimum distance",
    source_ids=[EXCEED_SOURCE],
)
WHEELED_IS_VEHICLE = TermPair(child="wheeled vehicle", parent="vehicle")
SOURCE = DraftInput(
    terms=TERMS,
    predicates=[REQUIRE, TRAVEL, EXCEED],
    triples=[REQUIRES_ROAD, TRAVELS_ROAD, TRAVELS_DISTANCE, DISTANCE_EXCEEDS],
    kind_pairs=[WHEELED_IS_VEHICLE],
)
ENTITY_PREFS = {"wheeled vehicle", "vehicle", "Convoy Alpha", "road"}


def entity(pref: str, kind: str) -> DraftEntity:
    return DraftEntity.model_validate(
        {
            "entity_id": uuid.uuid4(),
            "cluster_id": uuid.uuid4(),
            "kind": kind,
            "pref": pref,
            "alter": [],
            "hidden": [],
            "source_ids": [],
        }
    )


def test_draft_entities_make_one_entity_per_class_or_individual_cluster() -> None:
    entities = draft_entities(SOURCE)
    kinds = [(item.cluster_id, item.pref, item.kind) for item in entities]
    expected = [
        (WHEELED_ID, "wheeled vehicle", "class"),
        (VEHICLE_ID, "vehicle", "class"),
        (CONVOY_ID, "Convoy Alpha", "individual"),
        (ROAD_ID, "road", "class"),
    ]
    assert kinds == expected, f"entities were {kinds}"
    road = entities[-1]
    assert (road.alter, road.hidden) == (["route"], ["roads"]), f"road names {road}"


def test_draft_entities_carry_the_sources_of_every_triple_naming_them() -> None:
    sources = {item.pref: item.source_ids for item in draft_entities(SOURCE)}
    expected = {
        "wheeled vehicle": [REQUIRE_SOURCE],
        "vehicle": [],
        "Convoy Alpha": [TRAVEL_ROAD_SOURCE, TRAVEL_DISTANCE_SOURCE],
        "road": [REQUIRE_SOURCE, TRAVEL_ROAD_SOURCE],
    }
    assert sources == expected, f"sources were {sources}"


def test_draft_properties_type_each_property_by_the_objects_of_its_edges() -> None:
    properties = draft_properties(SOURCE, ENTITY_PREFS)
    typed = [(item.pref, item.property_type, item.source_ids) for item in properties]
    expected = [
        ("require", "object", [REQUIRE_SOURCE]),
        ("travel", "object", [TRAVEL_ROAD_SOURCE]),
        ("travel", "datatype", [TRAVEL_DISTANCE_SOURCE]),
        ("exceed", "object", [EXCEED_SOURCE]),
    ]
    assert typed == expected, f"properties were {typed}"


def test_draft_properties_give_both_types_of_one_predicate_its_names() -> None:
    travel = [item for item in draft_properties(SOURCE, ENTITY_PREFS) if item.pref == "travel"]
    names = {
        (item.cluster_id, tuple(item.alter), tuple(item.hidden), item.definition) for item in travel
    }
    expected = {(TRAVEL.cluster_id, ("move",), ("travels",), TRAVEL.definition)}
    assert names == expected, f"names were {names}"
    assert travel[0].property_id != travel[1].property_id, "both types share one id"


def test_draft_tbox_links_each_edge_to_the_property_of_its_object_type() -> None:
    draft = draft_tbox(SOURCE).draft
    pref_of = {item.entity_id: item.pref for item in draft.entities}
    property_of = {item.property_id: (item.pref, item.property_type) for item in draft.properties}
    edges = [
        (
            pref_of[edge.subject_entity_id],
            property_of[edge.property_id] if edge.property_id else edge.relation,
            pref_of.get(edge.object_entity_id) if edge.object_entity_id else edge.object_text,
            edge.source_ids,
        )
        for edge in draft.edges
    ]
    expected = [
        ("wheeled vehicle", ("require", "object"), "road", [REQUIRE_SOURCE]),
        ("Convoy Alpha", ("travel", "object"), "road", [TRAVEL_ROAD_SOURCE]),
        ("Convoy Alpha", ("travel", "datatype"), "two kilometers", [TRAVEL_DISTANCE_SOURCE]),
        ("wheeled vehicle", "subclass_of", "vehicle", []),
    ]
    assert edges == expected, f"edges were {edges}"


def test_draft_tbox_counts_the_triples_whose_subject_is_a_value() -> None:
    result = draft_tbox(SOURCE)
    assert result.value_subject_triples == 1, f"count was {result.value_subject_triples}"
    sources = [edge.source_ids for edge in result.draft.edges]
    assert [EXCEED_SOURCE] not in sources, f"the value subject triple made an edge: {sources}"


def test_subclass_edges_join_two_different_classes_once() -> None:
    wheeled = entity("wheeled vehicle", "class")
    vehicle = entity("vehicle", "class")
    convoy = entity("Convoy Alpha", "individual")
    pairs = [
        WHEELED_IS_VEHICLE,
        WHEELED_IS_VEHICLE,
        TermPair(child="Convoy Alpha", parent="vehicle"),
        TermPair(child="vehicle", parent="vehicle"),
        TermPair(child="tracked vehicle", parent="vehicle"),
    ]
    edges = subclass_edges(pairs, [wheeled, vehicle, convoy])
    links = [(edge.relation, edge.subject_entity_id, edge.object_entity_id) for edge in edges]
    assert links == [("subclass_of", wheeled.entity_id, vehicle.entity_id)], f"edges {links}"
    assert (edges[0].property_id, edges[0].object_text) == (None, None), f"edge {edges[0]}"

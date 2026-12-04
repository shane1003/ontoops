from uuid import UUID

from conceptualizer.config import RELATION_CONTAINS, RELATION_SHARES
from conceptualizer.models import NodeRelation, TermNode, TermStructure
from tboxcraft.models import (
    DraftEdge,
    DraftEntity,
    DraftProperty,
    GraphSource,
    TboxDraft,
)

BASE_IRI = "http://ontoops.local/default/"
DOCUMENT_ID = UUID(int=1)
GUIDE_PARAGRAPH = UUID(int=2)
ROUTE_PARAGRAPH = UUID(int=3)
REQUIRE_SOURCE = UUID(int=11)
TRAVEL_SOURCE = UUID(int=12)
DISTANCE_SOURCE = UUID(int=13)
ROUTE_CQ = UUID(int=71)
TRAVEL_CQ = UUID(int=72)
WHEEL_CQ = UUID(int=73)
WHEELED = DraftEntity(
    entity_id=UUID(int=21),
    cluster_id=UUID(int=31),
    kind="class",
    pref="wheeled vehicle",
    alter=[],
    hidden=[],
    source_ids=[REQUIRE_SOURCE],
)
VEHICLE = DraftEntity(
    entity_id=UUID(int=22),
    cluster_id=UUID(int=32),
    kind="class",
    pref="vehicle",
    alter=[],
    hidden=[],
    source_ids=[],
)
ROAD = DraftEntity(
    entity_id=UUID(int=23),
    cluster_id=UUID(int=33),
    kind="class",
    pref="road",
    alter=["route"],
    hidden=["roads"],
    source_ids=[REQUIRE_SOURCE, TRAVEL_SOURCE],
)
CONVOY = DraftEntity(
    entity_id=UUID(int=24),
    cluster_id=UUID(int=34),
    kind="individual",
    pref="Convoy Alpha",
    alter=[],
    hidden=[],
    source_ids=[TRAVEL_SOURCE, DISTANCE_SOURCE],
)
REQUIRE = DraftProperty(
    property_id=UUID(int=41),
    cluster_id=UUID(int=51),
    property_type="object",
    pref="require",
    alter=[],
    hidden=[],
    definition="",
    source_ids=[REQUIRE_SOURCE],
)
TRAVEL_DEFINITION = "The subject moves along or over the object."
TRAVEL_OBJECT = DraftProperty(
    property_id=UUID(int=42),
    cluster_id=UUID(int=52),
    property_type="object",
    pref="travel",
    alter=["move"],
    hidden=["travels"],
    definition=TRAVEL_DEFINITION,
    source_ids=[TRAVEL_SOURCE],
)
TRAVEL_DATATYPE = TRAVEL_OBJECT.model_copy(
    update={
        "property_id": UUID(int=43),
        "property_type": "datatype",
        "source_ids": [DISTANCE_SOURCE],
    }
)
REQUIRES_ROAD = DraftEdge(
    edge_id=UUID(int=61),
    relation="asserts",
    subject_entity_id=WHEELED.entity_id,
    property_id=REQUIRE.property_id,
    object_entity_id=ROAD.entity_id,
    object_text=None,
    source_ids=[REQUIRE_SOURCE],
)
TRAVELS_ROAD = DraftEdge(
    edge_id=UUID(int=62),
    relation="asserts",
    subject_entity_id=CONVOY.entity_id,
    property_id=TRAVEL_OBJECT.property_id,
    object_entity_id=ROAD.entity_id,
    object_text=None,
    source_ids=[TRAVEL_SOURCE],
)
TRAVELS_DISTANCE = DraftEdge(
    edge_id=UUID(int=63),
    relation="asserts",
    subject_entity_id=CONVOY.entity_id,
    property_id=TRAVEL_DATATYPE.property_id,
    object_entity_id=None,
    object_text="two kilometers",
    source_ids=[DISTANCE_SOURCE],
)
WHEELED_IS_VEHICLE = DraftEdge(
    edge_id=UUID(int=64),
    relation="subclass_of",
    subject_entity_id=WHEELED.entity_id,
    property_id=None,
    object_entity_id=VEHICLE.entity_id,
    object_text=None,
    source_ids=[],
)
SAMPLE = GraphSource(
    document_id=DOCUMENT_ID,
    base_iri=BASE_IRI,
    draft=TboxDraft(
        entities=[WHEELED, VEHICLE, ROAD, CONVOY],
        properties=[REQUIRE, TRAVEL_OBJECT, TRAVEL_DATATYPE],
        edges=[REQUIRES_ROAD, TRAVELS_ROAD, TRAVELS_DISTANCE, WHEELED_IS_VEHICLE],
    ),
    paragraph_of={
        REQUIRE_SOURCE: GUIDE_PARAGRAPH,
        TRAVEL_SOURCE: ROUTE_PARAGRAPH,
        DISTANCE_SOURCE: ROUTE_PARAGRAPH,
    },
    # vehicle is quoted only through the lexicon entry of its word.
    word_paragraphs={VEHICLE.entity_id: [GUIDE_PARAGRAPH]},
    cq_paragraphs={
        ROUTE_CQ: GUIDE_PARAGRAPH,
        TRAVEL_CQ: ROUTE_PARAGRAPH,
        WHEEL_CQ: ROUTE_PARAGRAPH,
    },
    # two kilometers is a value, so it names no entity.
    structure=TermStructure(
        nodes=[
            TermNode(terms=["road"], cq_ids=[ROUTE_CQ, TRAVEL_CQ]),
            TermNode(terms=["Convoy Alpha", "two kilometers"], cq_ids=[TRAVEL_CQ]),
            TermNode(terms=["wheeled vehicle"], cq_ids=[ROUTE_CQ, WHEEL_CQ]),
        ],
        relations=[
            NodeRelation(first=0, second=1, relation=RELATION_CONTAINS, cq_ids=[TRAVEL_CQ]),
            NodeRelation(first=0, second=2, relation=RELATION_SHARES, cq_ids=[ROUTE_CQ]),
        ],
    ),
)


def iri(item_id: UUID) -> str:
    return f"{BASE_IRI}{item_id}"

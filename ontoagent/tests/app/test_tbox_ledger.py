import uuid

from app.models import (
    ClusterKindRow,
    ClusterName,
    ConceptSourceRow,
    ParagraphTriple,
    StoredCluster,
    TboxPlan,
    TripleDefinition,
)
from app.tbox_ledger import draft_input
from conceptualizer.models import MergedTriple, TermPair, WordCount
from tboxcraft.models import PredicateConcept, TermConcept

GUIDE_PARAGRAPH = uuid.uuid4()
ROUTE_PARAGRAPH = uuid.uuid4()
CONVOY = StoredCluster(
    cluster_id=uuid.uuid4(),
    kind="term",
    members=[
        WordCount(word="Convoy Alpha", occurrences=2),
        WordCount(word="the convoy", occurrences=1),
    ],
)
ROAD = StoredCluster(
    cluster_id=uuid.uuid4(), kind="term", members=[WordCount(word="road", occurrences=2)]
)
VEHICLE = StoredCluster(
    cluster_id=uuid.uuid4(),
    kind="term",
    members=[WordCount(word="vehicle", occurrences=3), WordCount(word="vehicles", occurrences=1)],
)
TRAVEL = StoredCluster(
    cluster_id=uuid.uuid4(),
    kind="predicate",
    members=[WordCount(word="travel", occurrences=2), WordCount(word="move", occurrences=1)],
)
CONVOY_NAME = ClusterName(
    cluster_id=CONVOY.cluster_id, pref="Convoy Alpha", alter=["the convoy"], hidden=[]
)
VEHICLE_NAME = ClusterName(
    cluster_id=VEHICLE.cluster_id, pref="vehicle", alter=[], hidden=["vehicles"]
)
TRAVEL_NAME = ClusterName(cluster_id=TRAVEL.cluster_id, pref="travel", alter=["move"], hidden=[])
TRAVELS_ID = uuid.uuid4()
FIRST_SOURCE = uuid.uuid4()
SECOND_SOURCE = uuid.uuid4()
THIRD_SOURCE = uuid.uuid4()
ALONG = "The subject moves along the object."
OVER = "The subject moves over the object."


def travels_in(paragraph_id: uuid.UUID) -> ParagraphTriple:
    """The concept triple Convoy Alpha travel road as concept_triples lists it in a paragraph."""
    return ParagraphTriple(
        triple_id=TRAVELS_ID,
        paragraph_id=paragraph_id,
        subject="Convoy Alpha",
        predicate="travel",
        object="road",
    )


PLAN = TboxPlan(
    clusters=[CONVOY, ROAD, VEHICLE, TRAVEL],
    names=[CONVOY_NAME, VEHICLE_NAME, TRAVEL_NAME],
    kinds=[
        ClusterKindRow(
            cluster_id=CONVOY.cluster_id, kind="individual", decided_by="rule", rule="subject"
        ),
        ClusterKindRow(cluster_id=ROAD.cluster_id, kind="class", decided_by="llm", rule="object"),
        ClusterKindRow(
            cluster_id=VEHICLE.cluster_id,
            kind="class",
            decided_by="rule",
            rule="subject_intensional",
        ),
    ],
    triples=[travels_in(GUIDE_PARAGRAPH), travels_in(ROUTE_PARAGRAPH)],
    sources=[
        ConceptSourceRow(concept_triple_id=TRAVELS_ID, triple_id=FIRST_SOURCE),
        ConceptSourceRow(concept_triple_id=TRAVELS_ID, triple_id=SECOND_SOURCE),
        ConceptSourceRow(concept_triple_id=TRAVELS_ID, triple_id=THIRD_SOURCE),
    ],
    definitions=[
        TripleDefinition(triple_id=FIRST_SOURCE, definition=OVER),
        TripleDefinition(triple_id=SECOND_SOURCE, definition=ALONG),
        TripleDefinition(triple_id=THIRD_SOURCE, definition=ALONG),
    ],
    # The lexicon spelled the head as the hidden plural.
    kind_pairs=[TermPair(child="wheeled vehicle", parent="vehicles")],
)


def test_draft_input_names_each_term_cluster_with_its_kind() -> None:
    terms = draft_input(PLAN).terms
    expected = [
        TermConcept(
            cluster_id=CONVOY.cluster_id,
            pref="Convoy Alpha",
            alter=["the convoy"],
            hidden=[],
            kind="individual",
        ),
        TermConcept(cluster_id=ROAD.cluster_id, pref="road", alter=[], hidden=[], kind="class"),
        TermConcept(
            cluster_id=VEHICLE.cluster_id,
            pref="vehicle",
            alter=[],
            hidden=["vehicles"],
            kind="class",
        ),
    ]
    assert terms == expected, f"terms were {terms}"


def test_draft_input_gives_a_predicate_its_most_common_definition() -> None:
    predicates = draft_input(PLAN).predicates
    expected = [
        PredicateConcept(
            cluster_id=TRAVEL.cluster_id, pref="travel", alter=["move"], hidden=[], definition=ALONG
        )
    ]
    assert predicates == expected, f"predicates were {predicates}"


def test_draft_input_lists_each_concept_triple_once_with_its_sources() -> None:
    triples = draft_input(PLAN).triples
    expected = [
        MergedTriple(
            subject="Convoy Alpha",
            predicate="travel",
            object="road",
            source_ids=[FIRST_SOURCE, SECOND_SOURCE, THIRD_SOURCE],
        )
    ]
    assert triples == expected, f"triples were {triples}"


def test_draft_input_renames_kind_pairs_to_prefs() -> None:
    pairs = draft_input(PLAN).kind_pairs
    expected = [TermPair(child="wheeled vehicle", parent="vehicle")]
    assert pairs == expected, f"pairs were {pairs}"

import uuid

from conceptualizer.config import RELATION_CONTAINS, RELATION_KIND_OF, RELATION_SHARES
from conceptualizer.models import ListedTriple, NodeRelation, SupportPair, TermNode, TermPair
from conceptualizer.structure import kind_of_relations, term_structure

PURPOSE = uuid.uuid4()
ROLE = uuid.uuid4()
TIMING = uuid.uuid4()
CONDUCTS = ListedTriple(
    triple_id=uuid.uuid4(), subject="Commanders", predicate="conduct", object="planning"
)
ENVISIONS = ListedTriple(
    triple_id=uuid.uuid4(), subject="Commanders", predicate="envision", object="desired future"
)
ASSISTS = ListedTriple(
    triple_id=uuid.uuid4(), subject="staff", predicate="assist", object="Commanders"
)
TRIPLES = [CONDUCTS, ENVISIONS, ASSISTS]


def pair(cq_id: uuid.UUID, triple: ListedTriple) -> SupportPair:
    return SupportPair(cq_id=cq_id, triple_id=triple.triple_id)


LAYERED_PAIRS = [
    pair(PURPOSE, CONDUCTS),
    pair(ROLE, CONDUCTS),
    pair(PURPOSE, ENVISIONS),
    pair(ROLE, ASSISTS),
    pair(TIMING, ASSISTS),
]


def test_term_structure_puts_terms_with_the_same_cqs_in_one_node() -> None:
    structure = term_structure(TRIPLES, [pair(PURPOSE, CONDUCTS)])
    expected = [TermNode(terms=["Commanders", "planning"], cq_ids=[PURPOSE])]
    assert structure.nodes == expected, f"nodes {structure.nodes}"
    assert structure.relations == [], f"relations {structure.relations}"


def test_term_structure_keeps_every_strict_containment() -> None:
    structure = term_structure(TRIPLES, LAYERED_PAIRS)
    terms = [node.terms for node in structure.nodes]
    assert terms == [["Commanders"], ["planning"], ["staff"], ["desired future"]], f"nodes {terms}"
    contains = [
        (item.first, item.second)
        for item in structure.relations
        if item.relation == RELATION_CONTAINS
    ]
    assert contains == [(0, 1), (0, 2), (0, 3), (1, 3)], f"containment {contains}"


def test_term_structure_records_shared_cqs_between_nodes_that_overlap() -> None:
    structure = term_structure(TRIPLES, LAYERED_PAIRS)
    shares = [item for item in structure.relations if item.relation == RELATION_SHARES]
    expected = [NodeRelation(first=1, second=2, relation=RELATION_SHARES, cq_ids=[ROLE])]
    assert shares == expected, f"shares {shares}"


def test_term_structure_without_support_is_empty() -> None:
    structure = term_structure(TRIPLES, [])
    assert structure.nodes == [], f"nodes {structure.nodes}"


KIND_NODES = [
    TermNode(terms=["attack"], cq_ids=[]),
    TermNode(terms=["deliberate attack", "hasty attack"], cq_ids=[]),
]


def test_kind_of_relations_join_the_nodes_of_both_terms() -> None:
    pairs = [TermPair(child="deliberate attack", parent="attack")]
    relations = kind_of_relations(KIND_NODES, pairs)
    expected = [NodeRelation(first=1, second=0, relation=RELATION_KIND_OF, cq_ids=[])]
    assert relations == expected, f"relations {relations}"


def test_kind_of_relations_skip_a_term_in_no_node() -> None:
    relations = kind_of_relations(KIND_NODES, [TermPair(child="frontal attack", parent="attack")])
    assert relations == [], f"relations {relations}"


def test_kind_of_relations_skip_terms_of_one_node() -> None:
    pairs = [TermPair(child="deliberate attack", parent="hasty attack")]
    relations = kind_of_relations(KIND_NODES, pairs)
    assert relations == [], f"relations {relations}"


def test_kind_of_relations_keep_one_relation_per_node_pair() -> None:
    pairs = [
        TermPair(child="deliberate attack", parent="attack"),
        TermPair(child="hasty attack", parent="attack"),
    ]
    relations = kind_of_relations(KIND_NODES, pairs)
    expected = [NodeRelation(first=1, second=0, relation=RELATION_KIND_OF, cq_ids=[])]
    assert relations == expected, f"relations {relations}"

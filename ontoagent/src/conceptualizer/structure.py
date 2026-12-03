import itertools
from collections import defaultdict
from uuid import UUID

from conceptualizer.config import RELATION_CONTAINS, RELATION_KIND_OF, RELATION_SHARES
from conceptualizer.models import (
    ListedTriple,
    NodeRelation,
    SupportPair,
    TermNode,
    TermPair,
    TermStructure,
)


def term_structure(triples: list[ListedTriple], pairs: list[SupportPair]) -> TermStructure:
    """Groups terms by the CQs their supported triples carry and relates the groups.

    Returns:
        Nodes by descending set size, then first term, and relations indexing into them.

    Note:
        Terms with the same CQ set form one node. A node contains another when its set is a strict
        superset, and two nodes share when their sets meet without containment.
    """
    triple_of = {triple.triple_id: triple for triple in triples}
    cqs_of: dict[str, set[UUID]] = defaultdict(set)
    for pair in pairs:
        triple = triple_of[pair.triple_id]
        cqs_of[triple.subject].add(pair.cq_id)
        cqs_of[triple.object].add(pair.cq_id)
    terms_of: dict[frozenset[UUID], list[str]] = defaultdict(list)
    for term in sorted(cqs_of):
        terms_of[frozenset(cqs_of[term])].append(term)
    # terms_of is keyed in first-term order and the sort is stable, so ties keep that order.
    sets = sorted(terms_of, key=len, reverse=True)
    nodes = [TermNode(terms=terms_of[cq_set], cq_ids=sorted(cq_set)) for cq_set in sets]
    relations = []
    for broader, narrower in itertools.permutations(range(len(sets)), 2):
        if sets[broader] > sets[narrower]:
            relations.append(
                NodeRelation(
                    first=broader,
                    second=narrower,
                    relation=RELATION_CONTAINS,
                    cq_ids=nodes[narrower].cq_ids,
                )
            )
    for first, second in itertools.combinations(range(len(sets)), 2):
        shared = sets[first] & sets[second]
        if shared and shared != sets[first] and shared != sets[second]:
            relations.append(
                NodeRelation(
                    first=first, second=second, relation=RELATION_SHARES, cq_ids=sorted(shared)
                )
            )
    return TermStructure(nodes=nodes, relations=relations)


def kind_of_relations(nodes: list[TermNode], pairs: list[TermPair]) -> list[NodeRelation]:
    """Turns term pairs into kind_of relations between the nodes that hold their terms.

    Args:
        nodes: The nodes of the document; each term sits in one node.
        pairs: Child and parent terms, a kind compound and its head.

    Returns:
        One relation per distinct (child node, parent node) in pair order, first being the child,
        with no CQs. A pair whose term is in no node, or whose terms share a node, gives none.
    """
    node_of: dict[str, int] = {}
    for index, node in enumerate(nodes):
        node_of.update(dict.fromkeys(node.terms, index))
    links: dict[tuple[int, int], None] = {}
    for pair in pairs:
        child = node_of.get(pair.child)
        parent = node_of.get(pair.parent)
        if child is not None and parent is not None and child != parent:
            links[child, parent] = None
    return [
        NodeRelation(first=child, second=parent, relation=RELATION_KIND_OF, cq_ids=[])
        for child, parent in links
    ]

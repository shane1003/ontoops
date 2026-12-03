from collections import Counter, defaultdict
from uuid import UUID

from app.concept_ledger import renames
from app.config import KIND_TERM
from app.models import ClusterName, TboxPlan
from conceptualizer.models import ClusterKind, MergedTriple, TermPair
from tboxcraft.models import DraftInput, PredicateConcept, TermConcept


def concept_triples(plan: TboxPlan) -> list[MergedTriple]:
    """Lists each concept triple once with its product triple ids, in first-row order."""
    source_ids: dict[UUID, list[UUID]] = defaultdict(list)
    for row in plan.sources:
        source_ids[row.concept_triple_id].append(row.triple_id)
    triples = {
        row.triple_id: MergedTriple(
            subject=row.subject,
            predicate=row.predicate,
            object=row.object,
            source_ids=source_ids[row.triple_id],
        )
        for row in plan.triples
    }
    return list(triples.values())


def predicate_definitions(plan: TboxPlan, triples: list[MergedTriple]) -> dict[str, str]:
    """Picks one definition per predicate pref: the most common among its product triples.

    Returns:
        The definition by predicate pref; a tie goes to the one met first in triple order.
    """
    definition_of = {row.triple_id: row.definition for row in plan.definitions}
    texts: dict[str, list[str]] = defaultdict(list)
    for triple in triples:
        texts[triple.predicate].extend(
            definition_of[source_id]
            for source_id in triple.source_ids
            if source_id in definition_of
        )
    return {
        predicate: Counter(found).most_common(1)[0][0]
        for predicate, found in texts.items()
        if found
    }


def draft_input(plan: TboxPlan) -> DraftInput:
    """Gathers the named, classified clusters, the concept triples and the kind pairs.

    Returns:
        Term clusters with their kind, predicate clusters with their definition, each concept
        triple once, and the kind compound and head entry texts renamed to their clusters' prefs.

    Note:
        A cluster of one word has no name row; its word is the pref.
    """
    triples = concept_triples(plan)
    definitions = predicate_definitions(plan, triples)
    name_of = {name.cluster_id: name for name in plan.names}
    kind_of: dict[UUID, ClusterKind] = {row.cluster_id: row.kind for row in plan.kinds}
    terms = []
    predicates = []
    for cluster in plan.clusters:
        single = ClusterName(
            cluster_id=cluster.cluster_id, pref=cluster.members[0].word, alter=[], hidden=[]
        )
        name = name_of.get(cluster.cluster_id, single)
        if cluster.kind == KIND_TERM:
            terms.append(
                TermConcept(
                    cluster_id=name.cluster_id,
                    pref=name.pref,
                    alter=name.alter,
                    hidden=name.hidden,
                    kind=kind_of[cluster.cluster_id],
                )
            )
            continue
        predicates.append(
            PredicateConcept(
                cluster_id=name.cluster_id,
                pref=name.pref,
                alter=name.alter,
                hidden=name.hidden,
                definition=definitions.get(name.pref, ""),
            )
        )
    terms_of = renames(plan.clusters, plan.names).terms
    pairs = [
        TermPair(
            child=terms_of.get(pair.child, pair.child),
            parent=terms_of.get(pair.parent, pair.parent),
        )
        for pair in plan.kind_pairs
    ]
    return DraftInput(terms=terms, predicates=predicates, triples=triples, kind_pairs=pairs)

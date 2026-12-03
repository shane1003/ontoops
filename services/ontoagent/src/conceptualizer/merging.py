from conceptualizer.models import ListedTriple, MergedTriple, Renames


def merge_triples(triples: list[ListedTriple], renames: Renames) -> list[MergedTriple]:
    """Renames each word to its cluster's pref and merges triples that become identical.

    Returns:
        Merged triples in order of their first source, each keeping every source id.
    """
    merged: dict[tuple[str, str, str], MergedTriple] = {}
    for triple in triples:
        subject = renames.terms.get(triple.subject, triple.subject)
        predicate = renames.predicates.get(triple.predicate, triple.predicate)
        target = renames.terms.get(triple.object, triple.object)
        entry = merged.setdefault(
            (subject, predicate, target),
            MergedTriple(subject=subject, predicate=predicate, object=target, source_ids=[]),
        )
        entry.source_ids.append(triple.triple_id)
    return list(merged.values())

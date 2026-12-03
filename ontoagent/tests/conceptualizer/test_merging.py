import uuid

from conceptualizer.merging import merge_triples
from conceptualizer.models import ListedTriple, Renames


def listed(subject: str, predicate: str, object_: str) -> ListedTriple:
    return ListedTriple(
        triple_id=uuid.uuid4(), subject=subject, predicate=predicate, object=object_
    )


CONDUCTS = listed("Commanders", "conduct", "planning")
COMMANDER_CONDUCTS = listed("commander", "conduct", "planning")
STAFF_ASSISTS = listed("staff", "assist", "commander")
COMMANDER_RENAMED = Renames(terms={"commander": "Commanders"}, predicates={})
NO_RENAMES = Renames(terms={}, predicates={})


def test_merge_triples_merges_triples_made_identical_by_renaming() -> None:
    merged = merge_triples([CONDUCTS, COMMANDER_CONDUCTS], COMMANDER_RENAMED)
    assert len(merged) == 1, f"merged {merged}"
    expected = [CONDUCTS.triple_id, COMMANDER_CONDUCTS.triple_id]
    assert merged[0].source_ids == expected, f"sources {merged[0].source_ids}"


def test_merge_triples_renames_objects_too() -> None:
    (merged,) = merge_triples([STAFF_ASSISTS], COMMANDER_RENAMED)
    assert merged.object == "Commanders", f"object {merged.object}"


def test_merge_triples_keeps_a_word_without_rename() -> None:
    (merged,) = merge_triples([STAFF_ASSISTS], NO_RENAMES)
    assert (merged.subject, merged.object) == ("staff", "commander"), f"merged {merged}"


def test_merge_triples_renames_predicates_apart_from_terms() -> None:
    renames = Renames(terms={}, predicates={"commander": "lead"})
    (merged,) = merge_triples([COMMANDER_CONDUCTS], renames)
    assert merged.subject == "commander", f"subject {merged.subject}"


def test_merge_triples_keeps_the_order_of_first_sources() -> None:
    merged = merge_triples([STAFF_ASSISTS, CONDUCTS, COMMANDER_CONDUCTS], COMMANDER_RENAMED)
    assert [item.predicate for item in merged] == ["assist", "conduct"], f"merged {merged}"


def test_merge_triples_with_no_triples_returns_none() -> None:
    assert merge_triples([], COMMANDER_RENAMED) == [], "merging nothing returned triples"

import math
import uuid

import numpy as np
import pytest
from fake_models import WordEmbedder

from conceptualizer.clustering import (
    cluster_definitions,
    cluster_words,
    complete_linkage,
    count_words,
    link_words,
    sum_by_predicate,
    unit,
)
from conceptualizer.config import TAU_HIGH, TAU_LOW
from conceptualizer.errors import EmbeddingCountError
from conceptualizer.models import (
    DefinedPredicate,
    ListedTriple,
    WordClusters,
    WordCount,
)

BELOW_HIGH = math.nextafter(TAU_HIGH, 0)
BELOW_LOW = math.nextafter(TAU_LOW, 0)
COMMANDERS = WordCount(word="Commanders", occurrences=1)
COMMANDER = WordCount(word="commander", occurrences=1)
PLANNING = WordCount(word="planning", occurrences=2)
TRIO = [COMMANDERS, COMMANDER, PLANNING]
MERGING_VECTORS = {
    "Commanders": [1.0, 0.0, 0.0],
    "commander": [1.0, 0.0, 0.0],
    "planning": [0.0, 1.0, 0.0],
}
FEBA = WordCount(word="FEBA", occurrences=1)
MAIN_BATTLE_AREA = WordCount(word="main battle area", occurrences=1)
SECURITY_AREA = WordCount(word="security area", occurrences=1)
SECURITY_ZONE = WordCount(word="security zone", occurrences=1)
# Only security area and security zone fall inside the gray band.
GRAY_VECTORS = {
    "FEBA": [0.0, 2.0, 1.0],
    "main battle area": [0.0, 0.0, 1.0],
    "security area": [2.0, 1.0, 0.0],
    "security zone": [3.0, 0.0, 0.0],
}


def triple(subject: str, predicate: str) -> ListedTriple:
    return ListedTriple(
        triple_id=uuid.uuid4(), subject=subject, predicate=predicate, object="planning"
    )


def cosine_matrix(size: int, cosines: dict[tuple[int, int], float]) -> np.ndarray:
    """A symmetric cosine matrix with 1.0 on the diagonal, the given pairs, and 0.0 elsewhere."""
    matrix = np.eye(size)
    for (first, second), cosine in cosines.items():
        matrix[first, second] = cosine
        matrix[second, first] = cosine
    return matrix


class ShortEmbedder(WordEmbedder):
    """Drops the first vector, as a server that lost one input would."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents(texts)[1:]


def test_count_words_counts_subjects_and_objects_as_terms() -> None:
    triples = [triple("Commanders", "conduct"), triple("commander", "conduct")]
    counts = count_words(triples)
    assert counts.terms == [COMMANDERS, COMMANDER, PLANNING], f"terms {counts.terms}"
    expected = [WordCount(word="conduct", occurrences=len(triples))]
    assert counts.predicates == expected, f"predicates {counts.predicates}"


def test_unit_returns_unit_vectors() -> None:
    for vector in unit(list(GRAY_VECTORS.values())):
        length = math.hypot(*vector)
        assert math.isclose(length, 1.0), f"length {length}"


def test_unit_keeps_a_zero_vector_at_zero() -> None:
    vectors = unit([[1.0, 1.0], [0.0, 0.0]])
    assert vectors[-1] == [0.0, 0.0], f"last vector {vectors[-1]}"


def test_complete_linkage_merges_a_pair_at_the_threshold() -> None:
    groups = complete_linkage(cosine_matrix(len(TRIO), {(0, 1): TAU_HIGH}))
    assert groups == [[0, 1], [2]], f"groups {groups}"


def test_complete_linkage_keeps_a_pair_just_below_the_threshold_apart() -> None:
    groups = complete_linkage(cosine_matrix(len([COMMANDERS, COMMANDER]), {(0, 1): BELOW_HIGH}))
    assert groups == [[0], [1]], f"groups {groups}"


def test_complete_linkage_refuses_a_chain() -> None:
    cosines = cosine_matrix(len(TRIO), {(0, 1): 1.0, (1, 2): TAU_HIGH, (0, 2): TAU_LOW})
    groups = complete_linkage(cosines)
    assert groups == [[0, 1], [2]], f"groups {groups}"


def test_complete_linkage_takes_the_highest_pair_first() -> None:
    cosines = cosine_matrix(len(TRIO), {(0, 1): TAU_HIGH, (1, 2): 1.0, (0, 2): TAU_LOW})
    groups = complete_linkage(cosines)
    assert groups == [[0], [1, 2]], f"groups {groups}"


def test_complete_linkage_breaks_a_cosine_tie_by_pair_order() -> None:
    cosines = cosine_matrix(len(TRIO), {(0, 1): TAU_HIGH, (1, 2): TAU_HIGH, (0, 2): TAU_LOW})
    groups = complete_linkage(cosines)
    assert groups == [[0, 1], [2]], f"groups {groups}"


def test_complete_linkage_merges_a_group_whose_every_pair_is_close() -> None:
    cosines = cosine_matrix(len(TRIO), {(0, 1): 1.0, (1, 2): TAU_HIGH, (0, 2): TAU_HIGH})
    groups = complete_linkage(cosines)
    assert groups == [[0, 1, 2]], f"groups {groups}"


def test_link_words_makes_no_pair_below_tau_low() -> None:
    vectors = [[1.0, 0.0], [BELOW_LOW, math.sqrt(1.0 - BELOW_LOW * BELOW_LOW)]]
    result = link_words([COMMANDERS, PLANNING], vectors)
    members = [cluster.members for cluster in result.clusters]
    assert members == [[COMMANDERS], [PLANNING]], f"clusters {members}"
    assert result.gray_pairs == [], f"gray pairs {result.gray_pairs}"


def test_cluster_words_merges_words_with_the_same_vector() -> None:
    result = cluster_words(TRIO, WordEmbedder(MERGING_VECTORS))
    members = [cluster.members for cluster in result.clusters]
    assert members == [[COMMANDERS, COMMANDER], [PLANNING]], f"clusters {members}"
    assert result.gray_pairs == [], f"gray pairs {result.gray_pairs}"


def test_cluster_words_records_a_gray_pair_without_merging_it() -> None:
    words = [FEBA, MAIN_BATTLE_AREA, SECURITY_AREA, SECURITY_ZONE]
    result = cluster_words(words, WordEmbedder(GRAY_VECTORS))
    assert len(result.clusters) == len(words), f"clusters {result.clusters}"
    pairs = [(pair.first_word, pair.second_word) for pair in result.gray_pairs]
    assert pairs == [("security area", "security zone")], f"gray pairs {pairs}"
    cosine = result.gray_pairs[0].cosine
    assert TAU_LOW <= cosine < TAU_HIGH, f"gray cosine {cosine} is outside the gray band"


def test_cluster_words_embeds_each_word_once_in_one_list() -> None:
    embedder = WordEmbedder(MERGING_VECTORS)
    cluster_words(TRIO, embedder)
    assert embedder.calls == [["Commanders", "commander", "planning"]], f"calls {embedder.calls}"


def test_cluster_words_with_no_words_embeds_nothing() -> None:
    embedder = WordEmbedder(MERGING_VECTORS)
    result = cluster_words([], embedder)
    assert result.clusters == [], f"clusters {result.clusters}"
    assert embedder.calls == [], f"calls {embedder.calls}"


def test_cluster_words_keeps_a_single_word_alone() -> None:
    result = cluster_words([PLANNING], WordEmbedder(MERGING_VECTORS))
    members = [cluster.members for cluster in result.clusters]
    assert members == [[PLANNING]], f"clusters {members}"


def test_cluster_words_rejects_a_missing_vector() -> None:
    with pytest.raises(EmbeddingCountError, match="vectors for"):
        cluster_words(TRIO, ShortEmbedder(MERGING_VECTORS))


CHANGE = "The subject changes the object."
EFFECT = "The subject has an effect on the object."
HELP = "The subject helps the object."
PART_OF = "The subject has the object as a part."
MEMBER_OF = "The subject has the object as a member."
HOLDS = "The subject holds the object."
RAISE = "The subject makes the object greater."
LOWER = "The subject makes the object smaller."
MOVE = "The subject moves the object."
IS_A = "The subject is a kind of the object."
# RAISE and LOWER each sit about 0.707 from MOVE, under TAU_LOW; their mean points the way MOVE
# does. PART_OF and MEMBER_OF each sit about 0.535 from HOLDS; their mean sits about 0.894 from it.
DEFINITION_VECTORS = {
    CHANGE: [1.0, 0.0, 0.0],
    EFFECT: [1.0, 0.0, 0.0],
    HELP: [0.0, 1.0, 0.0],
    RAISE: [1.0, 1.0, 0.0],
    LOWER: [1.0, -1.0, 0.0],
    MOVE: [1.0, 0.0, 0.0],
    PART_OF: [2.0, 1.0, 3.0],
    MEMBER_OF: [2.0, 1.0, -3.0],
    HOLDS: [3.0, 0.0, 0.0],
    IS_A: [0.0, 0.0, 1.0],
    "assist": [0.0, 1.0, 0.0],
}


def defined(predicate: str, definition: str) -> DefinedPredicate:
    return DefinedPredicate(predicate=predicate, definition=definition)


def spelled(result: WordClusters) -> list[list[str]]:
    spelling = []
    for cluster in result.clusters:
        spelling.append([member.word for member in cluster.members])
    return spelling


def test_cluster_definitions_merges_predicates_whose_definitions_share_a_vector() -> None:
    items = [defined("affect", CHANGE), defined("influence", EFFECT), defined("support", HELP)]
    result = cluster_definitions(items, WordEmbedder(DEFINITION_VECTORS))
    words = spelled(result)
    assert words == [["affect", "influence"], ["support"]], f"clusters {words}"
    assert result.gray_pairs == [], f"gray pairs {result.gray_pairs}"


def test_cluster_definitions_keeps_predicates_with_different_definitions_apart() -> None:
    items = [defined("affect", CHANGE), defined("support", HELP)]
    result = cluster_definitions(items, WordEmbedder(DEFINITION_VECTORS))
    words = spelled(result)
    assert words == [["affect"], ["support"]], f"clusters {words}"


def test_cluster_definitions_uses_the_mean_of_a_predicate_s_definitions() -> None:
    items = [defined("shift", RAISE), defined("shift", LOWER), defined("move", MOVE)]
    result = cluster_definitions(items, WordEmbedder(DEFINITION_VECTORS))
    members = result.clusters[0].members
    assert len(result.clusters) == len([members]), f"clusters {result.clusters}"
    counted = [(member.word, member.occurrences) for member in members]
    assert counted == [("move", 1), ("shift", len([RAISE, LOWER]))], f"members {counted}"


def test_cluster_definitions_records_a_gray_pair_from_the_means() -> None:
    items = [
        defined("include", PART_OF),
        defined("include", MEMBER_OF),
        defined("contain", HOLDS),
    ]
    result = cluster_definitions(items, WordEmbedder(DEFINITION_VECTORS))
    assert len(result.clusters) == len(["contain", "include"]), f"clusters {result.clusters}"
    pairs = [(pair.first_word, pair.second_word) for pair in result.gray_pairs]
    assert pairs == [("contain", "include")], f"gray pairs {pairs}"
    assert TAU_LOW <= result.gray_pairs[0].cosine < TAU_HIGH, f"cosine {result.gray_pairs[0]}"


def test_cluster_definitions_counts_occurrences_per_triple() -> None:
    items = [defined("shift", RAISE), defined("shift", LOWER)]
    result = cluster_definitions(items, WordEmbedder(DEFINITION_VECTORS))
    occurrences = result.clusters[0].members[0].occurrences
    assert occurrences == len([RAISE, LOWER]), f"occurrences {occurrences}"


def test_cluster_definitions_embeds_every_definition_once_in_one_list() -> None:
    items = [defined("affect", CHANGE), defined("influence", EFFECT), defined("affect", CHANGE)]
    embedder = WordEmbedder(DEFINITION_VECTORS)
    cluster_definitions(items, embedder)
    assert embedder.calls == [[CHANGE, EFFECT, CHANGE]], f"calls {embedder.calls}"


def test_cluster_definitions_embeds_be_like_any_other_predicate() -> None:
    items = [defined("be", IS_A), defined("be", IS_A), defined("affect", CHANGE)]
    embedder = WordEmbedder(DEFINITION_VECTORS)
    result = cluster_definitions(items, embedder)
    assert embedder.calls == [[IS_A, IS_A, CHANGE]], f"calls {embedder.calls}"
    members = [cluster.members for cluster in result.clusters]
    expected = [
        [WordCount(word="affect", occurrences=1)],
        [WordCount(word="be", occurrences=len([IS_A, IS_A]))],
    ]
    assert members == expected, f"members {members}"


def test_cluster_definitions_with_no_items_embeds_nothing() -> None:
    embedder = WordEmbedder(DEFINITION_VECTORS)
    result = cluster_definitions([], embedder)
    assert result.clusters == [], f"clusters {result.clusters}"
    assert embedder.calls == [], f"calls {embedder.calls}"


def test_cluster_definitions_embeds_the_predicate_for_an_empty_definition() -> None:
    embedder = WordEmbedder(DEFINITION_VECTORS)
    result = cluster_definitions([defined("assist", "")], embedder)
    assert embedder.calls == [["assist"]], f"calls {embedder.calls}"
    members = [cluster.members for cluster in result.clusters]
    assert members == [[WordCount(word="assist", occurrences=1)]], f"members {members}"


def test_cluster_definitions_rejects_a_missing_vector() -> None:
    items = [defined("affect", CHANGE), defined("support", HELP)]
    with pytest.raises(EmbeddingCountError, match="vectors for"):
        cluster_definitions(items, ShortEmbedder(DEFINITION_VECTORS))


def test_sum_by_predicate_adds_the_vectors_of_one_predicate() -> None:
    items = [defined("shift", RAISE), defined("shift", LOWER), defined("move", MOVE)]
    sums = sum_by_predicate(items, [[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    assert sums == {"shift": [2.0, 0.0, 0.0], "move": [1.0, 0.0, 0.0]}, f"sums {sums}"

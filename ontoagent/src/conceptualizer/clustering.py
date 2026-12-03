import math
from collections import Counter
from operator import add

import numpy as np
from langchain_core.embeddings import Embeddings
from numpy.typing import NDArray

from conceptualizer.config import TAU_HIGH, TAU_LOW
from conceptualizer.errors import EmbeddingCountError
from conceptualizer.models import (
    DefinedPredicate,
    GrayPair,
    ListedTriple,
    WordCluster,
    WordClusters,
    WordCount,
    WordCounts,
)


def count_words(triples: list[ListedTriple]) -> WordCounts:
    """Counts subjects and objects as terms and predicates as predicates, sorted by word."""
    terms: Counter[str] = Counter()
    predicates: Counter[str] = Counter()
    for triple in triples:
        terms[triple.subject] += 1
        terms[triple.object] += 1
        predicates[triple.predicate] += 1
    return WordCounts(
        terms=[WordCount(word=word, occurrences=terms[word]) for word in sorted(terms)],
        predicates=[
            WordCount(word=word, occurrences=predicates[word]) for word in sorted(predicates)
        ],
    )


def unit(vectors: list[list[float]]) -> list[list[float]]:
    """Rescales each vector to unit length so a dot product is a cosine.

    Returns:
        The rescaled vectors; a zero vector stays zero.
    """
    scaled = []
    for vector in vectors:
        length = math.hypot(*vector) or 1.0
        scaled.append([value / length for value in vector])
    return scaled


def complete_linkage(cosines: NDArray[np.float64]) -> list[list[int]]:
    """Groups the rows of a symmetric cosine matrix with union-find under the complete-linkage rule.

    Returns:
        Groups of row indexes, each sorted, ordered by their smallest index.

    Note:
        Pairs at or above TAU_HIGH are tried in descending cosine order, ties in ascending (first,
        second) order, and two groups merge only when every pair drawn across them is at or above
        TAU_HIGH.

    >>> complete_linkage(np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    [[0, 1], [2]]
    """
    size = len(cosines)
    group_of = list(range(size))
    members = {index: [index] for index in range(size)}
    candidates = np.argwhere(np.triu(cosines >= TAU_HIGH, k=1))
    order = np.argsort(-cosines[candidates[:, 0], candidates[:, 1]], kind="stable")
    for first, second in candidates[order].tolist():
        left = group_of[first]
        right = group_of[second]
        if left == right:
            continue
        if not (cosines[np.ix_(members[left], members[right])] >= TAU_HIGH).all():
            continue
        for index in members[right]:
            group_of[index] = left
        members[left].extend(members.pop(right))
    return sorted(sorted(group) for group in members.values())


def link_words(words: list[WordCount], vectors: list[list[float]]) -> WordClusters:
    """Clusters words under the complete-linkage rule, given one unit vector per word in order.

    Returns:
        The clusters and the unmerged gray pairs from TAU_LOW up to TAU_HIGH.
    """
    if not words:
        return WordClusters(clusters=[], gray_pairs=[])
    matrix = np.asarray(vectors, dtype=np.float64)
    cosines = matrix @ matrix.T
    clusters = []
    for group in complete_linkage(cosines):
        clusters.append(WordCluster(members=[words[index] for index in group]))
    gray = np.argwhere(np.triu((cosines >= TAU_LOW) & (cosines < TAU_HIGH), k=1))
    gray_pairs = [
        GrayPair(
            first_word=words[first].word,
            second_word=words[second].word,
            cosine=float(cosines[first, second]),
        )
        for first, second in gray.tolist()
    ]
    return WordClusters(clusters=clusters, gray_pairs=gray_pairs)


def cluster_words(words: list[WordCount], embedder: Embeddings) -> WordClusters:
    """Clusters the words of one kind from one document by the cosine of their embeddings.

    Raises:
        EmbeddingCountError: when the model returns a different number of vectors than words.

    Note:
        Each word is embedded alone, without context.
    """
    if not words:
        return WordClusters(clusters=[], gray_pairs=[])
    vectors = unit(embedder.embed_documents([item.word for item in words]))
    if len(vectors) != len(words):
        raise EmbeddingCountError(
            f"embedding returned {len(vectors)} vectors for {len(words)} words"
        )
    return link_words(words, vectors)


def sum_by_predicate(
    items: list[DefinedPredicate], vectors: list[list[float]]
) -> dict[str, list[float]]:
    """Adds up the vectors of each predicate's triples, given one vector per item in order."""
    sums: dict[str, list[float]] = {}
    for item, vector in zip(items, vectors, strict=True):
        total = sums.get(item.predicate)
        sums[item.predicate] = list(vector) if total is None else list(map(add, total, vector))
    return sums


def cluster_definitions(items: list[DefinedPredicate], embedder: Embeddings) -> WordClusters:
    """Clusters the predicates of one document by the unit mean of their definition embeddings.

    Returns:
        Predicate clusters whose members count the triples of their predicate.

    Raises:
        EmbeddingCountError: when the model returns a different number of vectors than
            definitions.

    Note:
        Each triple's definition is embedded alone and the unit vectors are averaged per predicate.
    """
    counts = Counter(item.predicate for item in items)
    # An empty definition embeds its predicate string.
    texts = [item.definition or item.predicate for item in items]
    vectors = embedder.embed_documents(texts) if texts else []
    if len(vectors) != len(texts):
        raise EmbeddingCountError(
            f"embedding returned {len(vectors)} vectors for {len(texts)} definitions"
        )
    sums = sum_by_predicate(items, unit(vectors))
    words = [WordCount(word=predicate, occurrences=counts[predicate]) for predicate in sorted(sums)]
    return link_words(words, unit([sums[item.word] for item in words]))

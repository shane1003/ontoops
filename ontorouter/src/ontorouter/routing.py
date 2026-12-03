"""The two tiers: confirmed exact matches, then lexical suggestions."""

from dataclasses import dataclass, field

from ontorouter.config import (
    LEXICAL_CANDIDATE_KEYS,
    LEXICAL_MIN_SCORE,
    SUGGESTION_COUNT_DEFAULT,
)
from ontorouter.store import Row, TtlStore, normalize_term

LABEL_PRECEDENCE = {"PREF": 0, "ALTER": 1, "HIDDEN": 2}


@dataclass(frozen=True)
class Options:
    """How one lookup runs.

    Attributes:
        k: Cap on lexical suggestions. Results are never capped.
        tiers: ``exact`` returns results only; ``lexical`` adds the suggestion channel.
        min_score: Admission threshold for a suggestion on the [0, 1] scale.
        candidate_keys: How many keys the lexical channel takes from the fuzzy scan.
    """

    k: int = SUGGESTION_COUNT_DEFAULT
    tiers: str = "lexical"
    min_score: float = LEXICAL_MIN_SCORE
    candidate_keys: int = LEXICAL_CANDIDATE_KEYS


@dataclass(frozen=True)
class Suggestion(Row):
    """A row proposed by the lexical channel, with how close its label was to the query."""

    score: float


@dataclass(frozen=True)
class Outcome:
    """The full answer for one term."""

    normalized_key: str
    results: list[Row]
    lexical: list[Suggestion] = field(default_factory=list[Suggestion])
    tiers_executed: list[str] = field(default_factory=list[str])


@dataclass(frozen=True, order=True)
class Rank:
    """Orders rows best first: score, then label form, then graph and IRI."""

    negated_score: float
    label_precedence: int
    graph_id: str
    iri: str


def rank(row: Row) -> Rank:
    score = row.score if isinstance(row, Suggestion) else 0.0
    return Rank(-score, LABEL_PRECEDENCE[row.label_form], row.graph_id, row.iri)


def best_per_pointer[R: Row](rows: list[R]) -> list[R]:
    """Keeps the best row per (graph_id, IRI), best first, independent of arrival order."""
    best: dict[tuple[str, str], R] = {}
    for row in sorted(rows, key=rank):
        best.setdefault((row.graph_id, row.iri), row)
    return list(best.values())


class Router:
    """Answers lookups over one store.

    Args:
        store: The loaded surface forms.
        defaults: Options used when a lookup passes none.
    """

    def __init__(self, store: TtlStore, defaults: Options) -> None:
        self.store = store
        self.defaults = defaults

    def lookup(self, term: str, options: Options | None = None) -> Outcome:
        """Routes one term.

        Args:
            term: The raw term.
            options: Overrides the router defaults.

        Returns:
            Confirmed results, and lexical suggestions unless ``tiers`` is ``exact``. A
            suggestion never repeats a result, so ``k`` buys alternatives.
        """
        options = options or self.defaults
        key = normalize_term(term)
        results = best_per_pointer(self.store.folded(key))
        if options.tiers == "exact":
            return Outcome(key, results, tiers_executed=["exact"])
        near = [
            match
            for match in self.store.nearest(key, options.candidate_keys)
            if match.score >= options.min_score
        ]
        suggested: list[Suggestion] = []
        for match in near:
            suggested.extend(
                Suggestion(**vars(row), score=match.score) for row in self.store.exact(match.key)
            )
        confirmed = {(row.graph_id, row.iri) for row in results}
        lexical = [
            suggestion
            for suggestion in best_per_pointer(suggested)
            if (suggestion.graph_id, suggestion.iri) not in confirmed
        ]
        return Outcome(key, results, lexical[: options.k], ["exact", "lexical"])

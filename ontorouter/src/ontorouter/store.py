"""Surface forms of OntoOps v1.5 TTL snapshots, held in memory.

v1.5 writes its product as files, one run directory per document run: ``*.tbox.ttl``,
``*.abox.ttl`` and ``*.prov.ttl``. The surface forms are the SKOS labels of each typed subject.
Provenance carries no labels and is not read.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

from rapidfuzz import fuzz, process
from rdflib import OWL, RDF, SKOS, Graph, URIRef

TERM_TYPES = {
    OWL.Class: "CLASS",
    OWL.ObjectProperty: "OBJECT_PROP",
    OWL.DatatypeProperty: "DATA_PROP",
    OWL.NamedIndividual: "INDIVIDUAL",
}
LABEL_FORMS = {SKOS.prefLabel: "PREF", SKOS.altLabel: "ALTER", SKOS.hiddenLabel: "HIDDEN"}
_SEPARATOR_RUN = re.compile(r"[\s_\-]+")
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")
_PLURAL_IES = re.compile(r"(?<=\S\S)ies(?!\S)")
_PLURAL_SUFFIX = re.compile(
    r"(?<=ss)es(?!\S)|(?<=\S[xz])es(?!\S)|(?<=\S[cs]h)es(?!\S)|(?<=\S\S[^siu\s])s(?!\S)"
)
SCORE_SCALE = 100


class UnroutableIriError(ValueError):
    """Raised when an IRI does not carry a derivable graph name."""


@dataclass(frozen=True)
class Row:
    """One surface form of one term in one graph."""

    graph_id: str
    iri: str
    term_type: str
    label_form: str
    pref_label: str | None


@dataclass(frozen=True)
class KeyMatch:
    """A stored key and how close it is to a query key, on the [0, 1] scale."""

    key: str
    score: float


def normalize_term(term: str) -> str:
    """Normalizes a term into the lookup key.

    NFC, lower case, every run of whitespace, underscores and hyphens collapsed into one space,
    then the ends stripped. Punctuation is kept.

    Args:
        term: A raw term or label.

    Returns:
        The lookup key.
    """
    folded = unicodedata.normalize("NFC", term).lower()
    return _SEPARATOR_RUN.sub(" ", folded).strip()


def folded_key(key: str) -> str:
    """Folds a lookup key so a plural or a trailing gloss still matches.

    Labels keep the source's surface form (``littorals``, ``threat COAs``,
    ``military aspects of terrain (OAKOC)``), so a query in the singular or without the gloss
    misses the exact key. Parentheticals are dropped and each word is singularized by plural
    suffix rules only (-ies, -sses, -es after s/x/z/ch/sh, -s; not -ss, -us, -is). Applied to
    both sides, so every exact match is also a folded match.

    Args:
        key: A normalized lookup key.

    Returns:
        The folded key.
    """
    without_gloss = _PARENTHETICAL.sub("", key)
    singular = _PLURAL_IES.sub("y", without_gloss)
    return " ".join(_PLURAL_SUFFIX.sub("", singular).split())


def graph_id_for(iri: str) -> str:
    """Names the graph an IRI belongs to.

    The IRI drops its last path segment: ``http://ontoops.local/sen/r0/<uuid>`` belongs to
    ``sen/r0``.

    Args:
        iri: A term IRI.

    Returns:
        The graph name.

    Raises:
        UnroutableIriError: If neither rule yields a name.
    """
    graph = urlsplit(iri).path.strip("/").rpartition("/")[0]
    if not graph:
        raise UnroutableIriError(f"IRI carries no derivable graph name: {iri!r}")
    return graph


def files_under(ttl_dir: Path) -> list[Path]:
    """Lists the TBox and ABox snapshots of the run directories directly under ``ttl_dir``.

    Only one level is read: older runs archived in deeper folders reuse the same namespaces and
    would collide with the current ones.

    Args:
        ttl_dir: The directory holding one directory per run.

    Returns:
        The snapshot files, sorted.
    """
    return sorted([*ttl_dir.glob("*/*.tbox.ttl"), *ttl_dir.glob("*/*.abox.ttl")])


def rows_by_key(path: Path) -> dict[str, list[Row]]:
    """Reads the surface forms of one snapshot.

    Args:
        path: A Turtle file.

    Returns:
        The rows of every typed subject, keyed by normalized label, in file order.
    """
    graph = Graph().parse(path, format="turtle")
    typed = [
        (subject, TERM_TYPES[kind], graph.value(subject, SKOS.prefLabel))  # pyright: ignore[reportArgumentType]
        for subject, kind in graph.subject_objects(RDF.type)
        if kind in TERM_TYPES and isinstance(subject, URIRef)
    ]
    rows: dict[str, list[Row]] = defaultdict(list)
    for (subject, term_type, preferred), (predicate, label_form) in product(
        typed, LABEL_FORMS.items()
    ):
        for label in graph.objects(subject, predicate):
            rows[normalize_term(str(label))].append(
                Row(
                    graph_id=graph_id_for(str(subject)),
                    iri=str(subject),
                    term_type=term_type,
                    label_form=label_form,
                    pref_label=None if preferred is None else str(preferred),
                )
            )
    return rows


class TtlStore:
    """Every surface form of the given snapshots, keyed by its normalized label.

    Loaded once: a snapshot does not change after its run, so a new run means a new store.

    Args:
        files: Turtle files to read.
    """

    def __init__(self, files: Iterable[Path]) -> None:
        self.files = list(files)
        self._rows: dict[str, list[Row]] = defaultdict(list)
        self._folded: dict[str, list[Row]] = defaultdict(list)
        for path in self.files:
            for key, rows in rows_by_key(path).items():
                self._rows[key].extend(rows)
                self._folded[folded_key(key)].extend(rows)
        self._keys = list(self._rows)

    @property
    def key_count(self) -> int:
        """The number of distinct normalized labels."""
        return len(self._keys)

    def exact(self, key: str) -> list[Row]:
        """Returns the rows whose normalized label is ``key``.

        Args:
            key: A normalized lookup key.

        Returns:
            The matching rows, in load order.
        """
        return list(self._rows.get(key, ()))

    def folded(self, key: str) -> list[Row]:
        """Returns the rows whose folded label equals the folded ``key``.

        Args:
            key: A normalized lookup key.

        Returns:
            The matching rows, a superset of ``exact(key)``.
        """
        return list(self._folded.get(folded_key(key), ()))

    def nearest(self, key: str, limit: int) -> list[KeyMatch]:
        """Scans every key with rapidfuzz for the ones closest to ``key``.

        A full scan rather than a prefix lookup, so a typo anywhere in the key still finds its
        target.

        Args:
            key: A normalized lookup key.
            limit: How many keys to return at most.

        Returns:
            The closest keys, best first.
        """
        matches = process.extract(key, self._keys, scorer=fuzz.ratio, limit=limit)
        return [KeyMatch(match, score / SCORE_SCALE) for match, score, _ in matches]

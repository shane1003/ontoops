from pathlib import Path

import pytest

from ontorouter.store import (
    KeyMatch,
    TtlStore,
    UnroutableIriError,
    files_under,
    folded_key,
    graph_id_for,
    normalize_term,
    rows_by_key,
)

NEAREST_LIMIT = 2


def test_only_tbox_and_abox_one_level_down_are_read(ttl_dir: Path) -> None:
    names = [str(path.relative_to(ttl_dir)) for path in files_under(ttl_dir)]
    assert names == ["equi/y.tbox.ttl", "sen/x.abox.ttl", "sen/x.tbox.ttl"], f"read {names}"


@pytest.mark.parametrize(
    ("iri", "graph"),
    [
        ("http://ontoops.local/sen/r0/5650c7bf", "sen/r0"),
    ],
)
def test_graph_id(iri: str, graph: str) -> None:
    assert graph_id_for(iri) == graph, f"{iri} was routed to {graph_id_for(iri)}"


@pytest.mark.parametrize("iri", ["http://ontoops.local/uuid", "urn:x:y", "http://x/#frag"])
def test_unroutable_iri(iri: str) -> None:
    with pytest.raises(UnroutableIriError, match="no derivable graph name"):
        graph_id_for(iri)


def test_normalize_collapses_separators_and_keeps_punctuation() -> None:
    key = normalize_term("  Grace__Period -- of  B. ")
    assert key == "grace period of b.", f"normalized to {key!r}"


def test_rows_carry_type_form_and_pref(ttl_dir: Path) -> None:
    store = TtlStore(files_under(ttl_dir))
    [hidden] = store.exact("paid to")
    assert (hidden.term_type, hidden.label_form, hidden.pref_label) == (
        "OBJECT_PROP",
        "HIDDEN",
        "pay to",
    ), f"hidden label row was {hidden}"
    [person] = store.exact("eleanor b. raynor")
    assert (person.graph_id, person.term_type) == ("sen/r0", "INDIVIDUAL"), f"person was {person}"
    [alter] = [row for row in store.exact("pay to") if row.graph_id == "equi/r0"]
    assert alter.pref_label is None, f"a term with no prefLabel got {alter.pref_label!r}"
    assert store.exact("untyped") == [], "a subject with no rdf:type must not be a term"
    assert store.exact("archived") == [], "a snapshot below the run directories must not be read"


@pytest.mark.parametrize(
    ("key", "folded"),
    [
        ("littorals", "littoral"),
        ("threat coas", "threat coa"),
        ("high-payoff targets", "high-payoff target"),
        ("military aspects of terrain (oakoc)", "military aspect of terrain"),
        ("activities", "activity"),
        ("boxes", "box"),
        ("lapses", "lapse"),
        ("processes", "process"),
        ("approaches", "approach"),
        ("process", "process"),
        ("status", "status"),
        ("analysis", "analysis"),
        ("gas", "gas"),
    ],
)
def test_folded_key(key: str, folded: str) -> None:
    assert folded_key(key) == folded, f"{key!r} folded to {folded_key(key)!r}, not {folded!r}"


def test_rows_by_key_reads_one_file_in_label_order(ttl_dir: Path) -> None:
    rows = rows_by_key(ttl_dir / "sen" / "x.tbox.ttl")
    expected = {"grace period", "grace term", "grace periodic", "pay to", "paid to", "lapse"}
    assert set(rows) == expected, f"unexpected keys {sorted(rows)}"
    forms = [row.label_form for row in rows["pay to"]]
    assert forms == ["PREF"], f"pay to is the preferred label, got {forms}"
    assert rows["paid to"][0].pref_label == "pay to", "hidden label lost its term's pref label"


def test_nearest_returns_scored_keys_best_first(ttl_dir: Path) -> None:
    matches = TtlStore(files_under(ttl_dir)).nearest("grace perod", limit=NEAREST_LIMIT)
    assert len(matches) == NEAREST_LIMIT, f"limit {NEAREST_LIMIT} must cap the matches: {matches}"
    assert all(isinstance(match, KeyMatch) for match in matches), "matches must be KeyMatch"
    assert matches[0].key == "grace period", f"best key was {matches[0].key}"
    assert 0 < matches[1].score <= matches[0].score <= 1, (
        f"scores not best first on [0, 1]: {matches}"
    )

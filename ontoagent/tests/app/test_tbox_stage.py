from uuid import UUID

import pytest
from app_factory import (
    ROUTE,
    TRAVEL_DEFINITION,
    classified_document,
    document_with_content,
    tbox_services,
)
from rdflib import PROV, Graph, URIRef

from app.errors import StageOrderError
from app.models import (
    TboxDrafted,
    TboxPromoted,
    TboxRequest,
    TboxVerified,
    VerificationBatch,
)
from app.store import Store
from app.tbox_stage import (
    draft_tbox_document,
    promote_tbox_document,
    render_document,
    verify_tbox_document,
)
from tboxcraft.models import Verification, VerificationReport

FLEET = "https://example.org/fleet/"
# wheeled vehicle, vehicle, road, cargo and Convoy Alpha; the two values are no entities.
ROUTE_ENTITIES = 5
# require, carry, exceed, and travel twice: once toward road, once toward two kilometers.
ROUTE_PROPERTIES = 5
# Four asserted triples and wheeled vehicle subclass_of vehicle; the exceed triple has a value
# subject.
ROUTE_EDGES = 5


def drafted(store: Store) -> UUID:
    document_id = classified_document(store)
    draft_tbox_document(document_id, tbox_services(store))
    return document_id


def test_draft_tbox_document_refuses_without_classified_clusters(store: Store) -> None:
    document_id = document_with_content(store, [ROUTE])
    with pytest.raises(StageOrderError, match="run concept-classify first"):
        draft_tbox_document(document_id, tbox_services(store))
    assert store.tbox_draft(document_id).entities == [], "draft rows were written"


def test_draft_tbox_document_drafts_entities_properties_and_edges(store: Store) -> None:
    document_id = classified_document(store)
    result = draft_tbox_document(document_id, tbox_services(store))
    expected = TboxDrafted(
        document_id=document_id,
        entities=ROUTE_ENTITIES,
        properties=ROUTE_PROPERTIES,
        edges=ROUTE_EDGES,
        value_subject_triples=1,
    )
    assert result == expected, f"result was {result}"
    draft = store.tbox_draft(document_id)
    travel = sorted(
        (item.property_type, item.definition) for item in draft.properties if item.pref == "travel"
    )
    expected_travel = [("datatype", TRAVEL_DEFINITION), ("object", TRAVEL_DEFINITION)]
    assert travel == expected_travel, f"travel properties were {travel}"
    literals = [edge.object_text for edge in draft.edges if edge.object_text]
    assert literals == ["two kilometers"], f"literal objects were {literals}"


def test_draft_tbox_document_rerun_writes_nothing(store: Store) -> None:
    document_id = classified_document(store)
    first = draft_tbox_document(document_id, tbox_services(store))
    stored = store.tbox_draft(document_id)
    second = draft_tbox_document(document_id, tbox_services(store))
    assert second == first, f"{first} then {second}"
    assert store.tbox_draft(document_id) == stored, "the rerun changed the draft"


def test_render_document_refuses_before_the_draft(store: Store) -> None:
    document_id = classified_document(store)
    with pytest.raises(StageOrderError, match="run tbox-draft first"):
        render_document(TboxRequest(document_id=document_id), store)


def test_render_document_uses_the_requested_base_iri(store: Store) -> None:
    document_id = drafted(store)
    graphs = render_document(TboxRequest(document_id=document_id, base_iri=FLEET), store)
    paragraph = URIRef(f"{FLEET}{store.paragraphs(document_id)[0].paragraph_id}")
    prov = Graph().parse(data=graphs.prov_ttl, format="turtle")
    quoting = set(prov.subjects(PROV.wasQuotedFrom, paragraph))
    # Everything but the subclass_of edge, which has no source triple.
    assert len(quoting) == ROUTE_ENTITIES + ROUTE_PROPERTIES + ROUTE_EDGES - 1, (
        f"items quoted from the paragraph were {quoting}"
    )
    texts = graphs.tbox_ttl + graphs.abox_ttl + graphs.prov_ttl
    assert "ontoops.local/default" not in texts, "the default base IRI leaked"


def test_verify_tbox_document_stores_a_passing_result_without_hermit(store: Store) -> None:
    document_id = drafted(store)
    result = verify_tbox_document(document_id, tbox_services(store))
    expected = TboxVerified(
        document_id=document_id,
        passed=True,
        syntax_ok=True,
        punning_ok=True,
        consistent=None,
        pitfalls=0,
    )
    assert result == expected, f"result was {result}"
    latest = store.latest_verification(document_id)
    assert latest is not None, "no verification was stored"
    assert latest.passed, f"stored verification was {latest}"


def test_promote_tbox_document_refuses_without_a_verification(store: Store) -> None:
    document_id = drafted(store)
    with pytest.raises(StageOrderError, match="run tbox-verify first"):
        promote_tbox_document(TboxRequest(document_id=document_id), tbox_services(store))


def test_promote_tbox_document_refuses_after_a_failed_verification(store: Store) -> None:
    document_id = drafted(store)
    verify_tbox_document(document_id, tbox_services(store))
    report = VerificationReport(
        syntax_error="", punned=["urn:example:vehicle"], reasoner_note="", oops_note="", pitfalls=[]
    )
    failed = Verification(
        passed=False, syntax_ok=True, punning_ok=False, consistent=None, report=report
    )
    store.add_verification(VerificationBatch(document_id=document_id, verification=failed))
    with pytest.raises(StageOrderError, match="run tbox-verify first"):
        promote_tbox_document(TboxRequest(document_id=document_id), tbox_services(store))


def test_promote_tbox_document_stores_a_snapshot_under_the_base_iri(store: Store) -> None:
    document_id = drafted(store)
    verify_tbox_document(document_id, tbox_services(store))
    request = TboxRequest(document_id=document_id, base_iri=FLEET)
    result = promote_tbox_document(request, tbox_services(store))
    expected = TboxPromoted(
        document_id=document_id,
        snapshot_id=result.snapshot_id,
        entities=ROUTE_ENTITIES,
        properties=ROUTE_PROPERTIES,
        edges=ROUTE_EDGES,
    )
    assert result == expected, f"result was {result}"
    with store.connection() as conn:
        row = conn.execute(
            "SELECT base_iri, tbox_ttl FROM onto_snapshot WHERE snapshot_id = %s",
            (result.snapshot_id,),
        ).fetchone()
    assert row is not None, "no snapshot was stored"
    base_iri, tbox_ttl = row
    assert base_iri == FLEET, f"base_iri was {base_iri}"
    assert render_document(request, store).tbox_ttl == tbox_ttl, "stored tbox differs"

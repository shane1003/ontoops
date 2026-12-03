import importlib.metadata
import uuid
from http import HTTPStatus

import httpx2
import openai
import pytest
from app_factory import (
    CONDUCT_DEFINITION,
    CONDUCTS,
    HEADING_PATH,
    MISATTACHED,
    PLANNING_VECTORS,
    PURPOSE,
    PURPOSE_CQ,
    PURPOSE_TEXT,
    SECURITY_ZONE,
    classified_document,
    document_with,
    document_with_content,
    document_with_drafts,
    services_with,
    tbox_services,
)
from fake_chat import (
    ACCEPT_OUTPUT,
    BE_KEY_OUTPUT,
    BE_KEY_SUBJECT,
    NO_VERDICT_OUTPUT,
    NO_VERDICT_REASON,
    REJECT_OUTPUT,
    ParagraphChat,
    paragraph_chat,
    triple_chat,
    triple_key,
    triples_json,
)
from fake_models import (
    DRIFTED_CHOICE_OUTPUT,
    WordEmbedder,
    cluster_kind_key,
    cluster_kind_output,
    definition_key,
    definitions_output,
    keyed_chat,
    kind_key,
    kinds_output,
    lexicon_key,
    question_key,
    supported_answers,
    words_output,
)
from fastapi import Request
from fastapi.testclient import TestClient
from langchain_core.exceptions import (
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelTimeoutError,
)

from app.main import create_app, error_response
from app.services import Services
from app.store import Store
from conceptualizer.models import ListedWord
from terminologizer.mapping import map_triples
from terminologizer.models import SourceParagraph, Triples

TEXT = "The security zone is a geographical area."
LLM_URL = "http://litellm.test/v1/chat/completions"
PATH = "/api/v1/indexing/triple-map"
REVIEW_PATH = "/api/v1/indexing/triple-review"
PROMOTE_PATH = "/api/v1/indexing/triple-promote"
SUPPORT_PATH = "/api/v1/indexing/concept-support"
LEXICON_PATH = "/api/v1/indexing/concept-lexicon"
CLUSTER_PATH = "/api/v1/indexing/concept-cluster"
PREFER_PATH = "/api/v1/indexing/concept-prefer"
VERIFY_PATH = "/api/v1/indexing/concept-verify"
STRUCTURE_PATH = "/api/v1/indexing/concept-structure"
CONCEPT_PATHS = [SUPPORT_PATH, LEXICON_PATH, CLUSTER_PATH, PREFER_PATH, VERIFY_PATH, STRUCTURE_PATH]
KIND_PATH = "/api/v1/indexing/concept-kind"
CLASSIFY_PATH = "/api/v1/indexing/concept-classify"
TBOX_DRAFT_PATH = "/api/v1/indexing/tbox-draft"
TBOX_VERIFY_PATH = "/api/v1/indexing/tbox-verify"
TBOX_PROMOTE_PATH = "/api/v1/indexing/tbox-promote"
TBOX_TTL_PATH = "/api/v1/indexing/tbox-ttl"
FLEET = "https://example.org/fleet/"
# classified_document's ROUTE: five entities, five properties (travel twice), four asserted
# triples and one subclass_of edge; the exceed triple has a value subject.
ROUTE_ENTITIES = 5
ROUTE_PROPERTIES = 5
ROUTE_EDGES = 5
PURPOSE_QUESTION = PURPOSE_CQ.question
STAGE_FAILED = "triple-map: 1 of 1 units failed; see the service log"


def client_for(store: Store, chat: ParagraphChat) -> TestClient:
    return TestClient(create_app(services_with(store, chat)))


def test_health_passes_with_the_package_version() -> None:
    client = client_for(Store(conninfo=""), paragraph_chat({}))
    response = client.get("/health")
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    media_type = response.headers["content-type"]
    assert media_type == "application/health+json", f"media type was {media_type}"
    expected = {"status": "pass", "version": importlib.metadata.version("ontoagent")}
    assert response.json() == expected, f"body was {response.json()}"


def test_info_names_the_package_and_its_version() -> None:
    client = client_for(Store(conninfo=""), paragraph_chat({}))
    response = client.get("/info")
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    expected = {"name": "ontoagent", "version": importlib.metadata.version("ontoagent")}
    assert response.json() == expected, f"body was {response.json()}"


def test_triple_map_returns_counts(store: Store) -> None:
    document_id = document_with(store, (TEXT,))
    client = client_for(store, paragraph_chat({TEXT: [triples_json(SECURITY_ZONE)]}))
    response = client.post(PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    expected = {"document_id": str(document_id), "paragraphs": 1, "triples": 1, "failed": 0}
    assert response.json() == expected, f"body was {response.json()}"


def test_triple_map_returns_404_for_a_document_without_paragraphs(store: Store) -> None:
    client = client_for(store, paragraph_chat({}))
    response = client.post(PATH, json={"document_id": str(uuid.uuid4())})
    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"
    assert "has no paragraphs" in response.json()["detail"], f"body was {response.json()}"


def test_triple_map_rejects_a_malformed_document_id(store: Store) -> None:
    client = client_for(store, paragraph_chat({}))
    response = client.post(PATH, json={"document_id": "not-a-uuid"})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, (
        f"status was {response.status_code}"
    )


def test_triple_map_maps_a_parse_failure_to_bad_gateway(store: Store) -> None:
    document_id = document_with(store, (TEXT,))
    client = client_for(store, paragraph_chat({TEXT: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]}))
    response = client.post(PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json()["detail"] == STAGE_FAILED, f"body was {response.json()}"
    assert BE_KEY_SUBJECT not in response.text, "model output leaked into the response"


def test_triple_map_maps_an_llm_timeout_to_bad_gateway(store: Store) -> None:
    document_id = document_with(store, (TEXT,))
    timeout = openai.APITimeoutError(request=httpx2.Request("POST", LLM_URL))
    client = client_for(store, paragraph_chat({TEXT: [timeout]}))
    response = client.post(PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json()["detail"] == STAGE_FAILED, f"body was {response.json()}"


def test_an_unwrapped_bad_request_maps_to_bad_gateway() -> None:
    # The embedding client raises openai errors unwrapped, as concept-cluster did on an empty word.
    request = httpx2.Request("POST", LLM_URL)
    error = openai.BadRequestError(
        "inputs cannot be empty", response=httpx2.Response(400, request=request), body=None
    )
    response = error_response(Request({"type": "http"}), error)
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"


def map_without_store(_document_id: uuid.UUID, services: Services) -> Triples:
    """Stands in for map_document: the model call of one stage, without the database."""
    return map_triples(SourceParagraph(heading_path=[], text=TEXT), services.chat)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ModelTimeoutError("model call timed out"), HTTPStatus.GATEWAY_TIMEOUT),
        (ModelConnectionError("model endpoint unreachable"), HTTPStatus.SERVICE_UNAVAILABLE),
        (ModelInvalidRequestError("inputs cannot be empty"), HTTPStatus.BAD_GATEWAY),
    ],
)
def test_model_errors_map_to_their_status(
    monkeypatch: pytest.MonkeyPatch, error: Exception, status: HTTPStatus
) -> None:
    monkeypatch.setattr("app.api.routes.indexing.map_document", map_without_store)
    chat = paragraph_chat({TEXT: [error]})
    response = client_for(Store(conninfo=""), chat).post(
        PATH, json={"document_id": str(uuid.uuid4())}
    )
    assert response.status_code == status, f"status was {response.status_code}"
    assert isinstance(response.json()["detail"], str), f"body was {response.json()}"
    assert len(chat.calls) == 1, "a model error was asked again"


def test_triple_map_rerun_after_success_maps_nothing(store: Store) -> None:
    document_id = document_with(store, (TEXT,))
    chat = paragraph_chat({TEXT: [triples_json(SECURITY_ZONE)]})
    client = client_for(store, chat)
    client.post(PATH, json={"document_id": str(document_id)})
    response = client.post(PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    assert response.json()["paragraphs"] == 0, f"body was {response.json()}"
    assert response.json()["triples"] == 0, f"body was {response.json()}"
    assert len(store.drafts(document_id)) == 1, "rerun changed the stored triples"
    assert chat.exhausted(), "a scripted response was never requested"


def test_triple_map_rerun_after_failure_maps_the_failed_paragraph(store: Store) -> None:
    document_id = document_with(store, (TEXT,))
    body = {"document_id": str(document_id)}
    failed = client_for(store, paragraph_chat({TEXT: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]})).post(
        PATH, json=body
    )
    assert failed.status_code == HTTPStatus.BAD_GATEWAY, f"status was {failed.status_code}"
    retry_chat = paragraph_chat({TEXT: [triples_json(SECURITY_ZONE)]})
    response = client_for(store, retry_chat).post(PATH, json=body)
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    assert response.json()["paragraphs"] == 1, f"body was {response.json()}"
    assert response.json()["triples"] == 1, f"body was {response.json()}"


def test_triple_review_returns_counts(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    chat = triple_chat(
        {triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT], triple_key(MISATTACHED): [REJECT_OUTPUT]}
    )
    response = client_for(store, chat).post(REVIEW_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    expected = {"document_id": str(document_id), "accepted": 1, "rejected": 1, "failed": 0}
    assert response.json() == expected, f"body was {response.json()}"


def test_triple_review_returns_404_for_a_document_without_paragraphs(store: Store) -> None:
    client = client_for(store, triple_chat({}))
    response = client.post(REVIEW_PATH, json={"document_id": str(uuid.uuid4())})
    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"
    assert "has no paragraphs" in response.json()["detail"], f"body was {response.json()}"


def test_triple_review_maps_a_parse_failure_to_bad_gateway(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    chat = triple_chat({triple_key(SECURITY_ZONE): [NO_VERDICT_OUTPUT, NO_VERDICT_OUTPUT]})
    response = client_for(store, chat).post(REVIEW_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json()["detail"] == "triple-review: 1 of 1 units failed; see the service log", (
        f"body was {response.json()}"
    )
    assert NO_VERDICT_REASON not in response.text, "model output leaked into the response"


def test_triple_promote_returns_the_product_count(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    chat = triple_chat(
        {triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT], triple_key(MISATTACHED): [REJECT_OUTPUT]}
    )
    client = client_for(store, chat)
    body = {"document_id": str(document_id)}
    client.post(REVIEW_PATH, json=body)
    response = client.post(PROMOTE_PATH, json=body)
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    expected = {"document_id": str(document_id), "triples": 1}
    assert response.json() == expected, f"body was {response.json()}"


def test_triple_promote_rerun_returns_the_same_count(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    chat = triple_chat({triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT]})
    client = client_for(store, chat)
    body = {"document_id": str(document_id)}
    client.post(REVIEW_PATH, json=body)
    first = client.post(PROMOTE_PATH, json=body)
    second = client.post(PROMOTE_PATH, json=body)
    assert first.status_code == HTTPStatus.OK, f"status was {first.status_code}"
    assert first.json()["triples"] == 1, f"body was {first.json()}"
    assert first.json() == second.json(), f"bodies were {first.json()} and {second.json()}"


def test_triple_promote_returns_404_for_a_document_without_paragraphs(store: Store) -> None:
    client = client_for(store, triple_chat({}))
    response = client.post(PROMOTE_PATH, json={"document_id": str(uuid.uuid4())})
    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"
    assert "has no paragraphs" in response.json()["detail"], f"body was {response.json()}"


PURPOSE_WORDS = [
    ListedWord(text="Commanders", kind="term"),
    ListedWord(text="planning", kind="term"),
    ListedWord(text="desired future", kind="other", head="future"),
]


def purpose_scripts() -> dict[str, list[str | Exception]]:
    """Both rounds of a one-paragraph document: the CQ is answered correctly from CONDUCTS twice."""
    return {
        question_key(PURPOSE_QUESTION): [
            *supported_answers("To envision a desired future.", "t1"),
            *supported_answers("To envision a desired future.", "t1"),
        ],
        definition_key(HEADING_PATH, PURPOSE_TEXT): [definitions_output(CONDUCT_DEFINITION)],
        lexicon_key(HEADING_PATH, PURPOSE_TEXT): [words_output(*PURPOSE_WORDS)],
    }


def test_concept_support_returns_counts(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    client = client_for(store, keyed_chat(purpose_scripts()))
    response = client.post(SUPPORT_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    calls = len([PURPOSE_CQ])
    expected = {
        "document_id": str(document_id),
        "calls": calls,
        "failed": 0,
        "cqs": 1,
        "triples": 1,
    }
    assert response.json() == expected, f"body was {response.json()}"


def test_concept_stages_run_in_order_over_http(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    chat = keyed_chat(purpose_scripts())
    client = TestClient(create_app(Services(store, chat, WordEmbedder(PLANNING_VECTORS))))
    body = {"document_id": str(document_id)}
    responses = [client.post(path, json=body) for path in CONCEPT_PATHS]
    statuses = [response.status_code for response in responses]
    assert statuses == [HTTPStatus.OK] * len(CONCEPT_PATHS), f"statuses were {statuses}"
    worded, clustered, preferred, verified, structured = [item.json() for item in responses[1:]]
    slots = len([CONDUCTS.subject, CONDUCTS.object])
    expected_lexicon = {
        "calls": 1,
        "words": len(PURPOSE_WORDS),
        "terms": slots,
        "aligned_slots": slots,
    }
    lexicon = {key: worded[key] for key in expected_lexicon}
    assert lexicon == expected_lexicon, f"body {worded}"
    assert clustered["calls"] == len([CONDUCTS]), f"body {clustered}"
    assert clustered["terms"] == len([CONDUCTS.subject, CONDUCTS.object]), f"body {clustered}"
    assert (preferred["calls"], preferred["concept_triples"]) == (0, 1), f"body {preferred}"
    assert verified["cqs"] == 1, f"body {verified}"
    expected = {
        "document_id": str(document_id),
        "nodes": 1,
        "contains": 0,
        "shares": 0,
        "kind_of": 0,
    }
    assert structured == expected, f"body was {structured}"
    assert chat.exhausted(), "a scripted response was never requested"


@pytest.mark.parametrize(
    "path",
    [
        *CONCEPT_PATHS,
        KIND_PATH,
        CLASSIFY_PATH,
        TBOX_DRAFT_PATH,
        TBOX_VERIFY_PATH,
        TBOX_PROMOTE_PATH,
    ],
)
def test_concept_stages_return_404_for_a_document_without_paragraphs(
    store: Store, path: str
) -> None:
    client = client_for(store, keyed_chat({}))
    response = client.post(path, json={"document_id": str(uuid.uuid4())})
    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"
    assert "has no paragraphs" in response.json()["detail"], f"body was {response.json()}"


def test_concept_cluster_returns_409_before_support(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    client = client_for(store, keyed_chat({}))
    response = client.post(CLUSTER_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run concept-support first" in response.json()["detail"], f"body {response.json()}"


def test_concept_support_maps_a_parse_failure_to_bad_gateway(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    scripts = purpose_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [DRIFTED_CHOICE_OUTPUT, DRIFTED_CHOICE_OUTPUT]
    client = client_for(store, keyed_chat(scripts))
    response = client.post(SUPPORT_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json() == {
        "detail": "source support: 1 of 1 units failed; see the service log"
    }, f"body was {response.json()}"


def test_concept_lexicon_returns_409_before_support(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    client = client_for(store, keyed_chat({}))
    response = client.post(LEXICON_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run concept-support first" in response.json()["detail"], f"body {response.json()}"


def test_concept_lexicon_maps_a_parse_failure_to_bad_gateway(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    scripts = purpose_scripts()
    scripts[lexicon_key(HEADING_PATH, PURPOSE_TEXT)] = [DRIFTED_CHOICE_OUTPUT] * 2
    client = client_for(store, keyed_chat(scripts))
    body = {"document_id": str(document_id)}
    client.post(SUPPORT_PATH, json=body)
    response = client.post(LEXICON_PATH, json=body)
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json() == {
        "detail": "concept-lexicon: 1 of 1 units failed; see the service log"
    }, f"body was {response.json()}"


def test_concept_kind_and_classify_run_after_structure_over_http(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    scripts = {
        # First, because the word list key is the opening of the kind message too.
        kind_key(HEADING_PATH, PURPOSE_TEXT): [kinds_output("intensional")],
        **purpose_scripts(),
        cluster_kind_key("planning"): [cluster_kind_output("class")],
    }
    chat = keyed_chat(scripts)
    client = TestClient(create_app(Services(store, chat, WordEmbedder(PLANNING_VECTORS))))
    body = {"document_id": str(document_id)}
    paths = [*CONCEPT_PATHS, KIND_PATH, CLASSIFY_PATH]
    responses = [client.post(path, json=body) for path in paths]
    statuses = [response.status_code for response in responses]
    assert statuses == [HTTPStatus.OK] * len(paths), f"statuses were {statuses}"
    labeled, classified = [item.json() for item in responses[-2:]]
    expected_kinds = {
        "document_id": str(document_id),
        "calls": 1,
        "failed": 0,
        "labeled": 1,
        "intensional": 1,
        "extensional": 0,
        "other": 0,
    }
    assert labeled == expected_kinds, f"body was {labeled}"
    expected_classes = {
        "document_id": str(document_id),
        "calls": 1,
        "failed": 0,
        "classes": 2,
        "individuals": 0,
        "values": 0,
        "by_rule": {"subject_intensional": 1},
        "llm_decided": 1,
    }
    assert classified == expected_classes, f"body was {classified}"
    assert chat.exhausted(), "a scripted response was never requested"


def test_concept_kind_returns_409_before_support(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    client = client_for(store, keyed_chat({}))
    response = client.post(KIND_PATH, json={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run concept-support first" in response.json()["detail"], f"body {response.json()}"


def test_concept_kind_maps_a_miscounted_answer_to_bad_gateway(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    scripts = {
        kind_key(HEADING_PATH, PURPOSE_TEXT): [kinds_output("intensional", "other")],
        **purpose_scripts(),
    }
    client = client_for(store, keyed_chat(scripts))
    body = {"document_id": str(document_id)}
    client.post(SUPPORT_PATH, json=body)
    response = client.post(KIND_PATH, json=body)
    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    assert response.json() == {
        "detail": "concept-kind: 1 of 1 units failed; see the service log"
    }, f"body was {response.json()}"


def test_concept_classify_returns_409_before_kinds(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    chat = keyed_chat(purpose_scripts())
    client = TestClient(create_app(Services(store, chat, WordEmbedder(PLANNING_VECTORS))))
    body = {"document_id": str(document_id)}
    for path in CONCEPT_PATHS:
        client.post(path, json=body)
    response = client.post(CLASSIFY_PATH, json=body)
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run concept-kind first" in response.json()["detail"], f"body {response.json()}"


def test_tbox_stages_run_in_order_over_http(store: Store) -> None:
    document_id = classified_document(store)
    client = TestClient(create_app(tbox_services(store)))
    body = {"document_id": str(document_id)}
    drafted = client.post(TBOX_DRAFT_PATH, json=body)
    verified = client.post(TBOX_VERIFY_PATH, json=body)
    promoted = client.post(TBOX_PROMOTE_PATH, json={**body, "base_iri": FLEET})
    rendered = client.get(TBOX_TTL_PATH, params={**body, "base_iri": FLEET})
    statuses = [item.status_code for item in [drafted, verified, promoted, rendered]]
    assert statuses == [HTTPStatus.OK] * len(statuses), f"statuses were {statuses}"
    expected_draft = {
        "document_id": str(document_id),
        "entities": ROUTE_ENTITIES,
        "properties": ROUTE_PROPERTIES,
        "edges": ROUTE_EDGES,
        "value_subject_triples": 1,
    }
    assert drafted.json() == expected_draft, f"body was {drafted.json()}"
    expected_verified = {
        "document_id": str(document_id),
        "passed": True,
        "syntax_ok": True,
        "punning_ok": True,
        "consistent": None,
        "pitfalls": 0,
    }
    assert verified.json() == expected_verified, f"body was {verified.json()}"
    assert promoted.json()["edges"] == expected_draft["edges"], f"body was {promoted.json()}"
    ttl = rendered.json()
    assert set(ttl) == {"tbox_ttl", "abox_ttl", "prov_ttl"}, f"keys were {set(ttl)}"
    assert f"@prefix od: <{FLEET}> ." in ttl["tbox_ttl"], f"tbox was {ttl['tbox_ttl']}"


def test_tbox_promote_returns_409_before_verify(store: Store) -> None:
    document_id = classified_document(store)
    client = TestClient(create_app(tbox_services(store)))
    body = {"document_id": str(document_id)}
    client.post(TBOX_DRAFT_PATH, json=body)
    response = client.post(TBOX_PROMOTE_PATH, json=body)
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run tbox-verify first" in response.json()["detail"], f"body {response.json()}"


def test_tbox_ttl_returns_409_before_the_draft(store: Store) -> None:
    document_id = classified_document(store)
    client = TestClient(create_app(tbox_services(store)))
    response = client.get(TBOX_TTL_PATH, params={"document_id": str(document_id)})
    assert response.status_code == HTTPStatus.CONFLICT, f"status was {response.status_code}"
    assert "run tbox-draft first" in response.json()["detail"], f"body {response.json()}"


@pytest.mark.parametrize("base_iri", ["https://example.org/fleet", "urn:fleet:", "http://a b/"])
def test_tbox_ttl_rejects_a_base_iri_that_cannot_prefix_an_id(store: Store, base_iri: str) -> None:
    client = TestClient(create_app(tbox_services(store)))
    params = {"document_id": str(uuid.uuid4()), "base_iri": base_iri}
    response = client.get(TBOX_TTL_PATH, params=params)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, (
        f"status was {response.status_code}"
    )

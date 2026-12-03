import hashlib
import importlib.metadata
import uuid
from http import HTTPStatus

import pytest
from app_factory import (
    SAMPLE_ANSWER,
    SAMPLE_PDF,
    SAMPLE_QUESTION,
    document_with,
    draft_on,
    services_with,
)
from fastapi.testclient import TestClient
from langchain_core.exceptions import (
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelTimeoutError,
)
from langchain_core.language_models import BaseChatModel
from scripted_chat import ScriptedChat, generated, passes, scripted_chat

from app.config import ACTION_ACCEPT, ACTION_REWRITE, CHECK_ORDER, REVIEWER_HUMAN
from app.main import create_app
from app.models import NewReview
from app.services import Services
from app.store import Store
from cq_generator.errors import CQLLMError
from cq_generator.generate import generate_cqs
from cq_generator.models import QAPair, SourceParagraph
from paragraph_extract import Paragraph
from paragraph_extract.errors import NoTextBlocksError

P = QAPair(question=SAMPLE_QUESTION, answer=SAMPLE_ANSWER)
FIXED = "What is the firing range of the K9 howitzer?"
STAGE_PATHS = [
    "/api/v1/indexing/paragraph-extract",
    "/api/v1/indexing/cq-generate",
    "/api/v1/indexing/cq-refine",
    "/api/v1/indexing/cq-regenerate",
    "/api/v1/indexing/cq-promote",
]
FILE = {"file": ("a.pdf", SAMPLE_PDF, "application/pdf")}


def client_for(store: Store, chat: BaseChatModel) -> TestClient:
    return TestClient(create_app(services_with(store, chat)))


def no_text_extractor(pdf: bytes) -> list[Paragraph]:
    raise NoTextBlocksError("ODL output has no text blocks to extract paragraphs from")


def clean_chat() -> ScriptedChat:
    return scripted_chat(generate=[generated(P)], **{name: [passes()] for name in CHECK_ORDER})


def test_health_passes_with_the_package_version() -> None:
    client = client_for(Store(conninfo=""), scripted_chat())

    response = client.get("/health")

    assert response.status_code == HTTPStatus.OK, f"got {response.status_code}"
    media_type = response.headers["content-type"]
    assert media_type == "application/health+json", f"got {media_type}"
    expected = {"status": "pass", "version": importlib.metadata.version("cq-generation")}
    assert response.json() == expected, f"got {response.json()}"


def test_info_names_the_package_and_its_version() -> None:
    client = client_for(Store(conninfo=""), scripted_chat())

    response = client.get("/info")

    assert response.status_code == HTTPStatus.OK, f"got {response.status_code}"
    expected = {"name": "cq-generation", "version": importlib.metadata.version("cq-generation")}
    assert response.json() == expected, f"got {response.json()}"


def test_upload_document_returns_id_name_and_sha256(store: Store) -> None:
    client = client_for(store, scripted_chat())

    response = client.post("/api/v1/indexing/documents", files=FILE, data={"name": "Order 7"})

    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    assert response.json()["name"] == "Order 7", f"got {response.json()}"
    expected = hashlib.sha256(SAMPLE_PDF).hexdigest()
    assert response.json()["sha256"] == expected, f"got {response.json()}"


def test_upload_document_defaults_the_name_to_the_file_name(store: Store) -> None:
    client = client_for(store, scripted_chat())

    response = client.post("/api/v1/indexing/documents", files=FILE)

    assert response.json()["name"] == "a.pdf", f"got {response.json()}"


def test_upload_document_rejects_an_empty_file(store: Store) -> None:
    client = client_for(store, scripted_chat())

    response = client.post(
        "/api/v1/indexing/documents", files={"file": ("a.pdf", b"", "application/pdf")}
    )

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, f"got {response.status_code}"


@pytest.mark.parametrize("path", STAGE_PATHS)
def test_indexing_stages_return_404_for_an_unknown_document(store: Store, path: str) -> None:
    client = client_for(store, scripted_chat())

    response = client.post(path, json={"document_id": str(uuid.uuid4())})

    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"
    assert "does not exist" in response.json()["detail"], f"got {response.json()}"


def test_indexing_run_promotes_the_accepted_drafts(store: Store) -> None:
    client = client_for(store, clean_chat())
    created = client.post("/api/v1/indexing/documents", files=FILE)
    body = {"document_id": created.json()["document_id"]}

    extracted = client.post("/api/v1/indexing/paragraph-extract", json=body)
    generated = client.post("/api/v1/indexing/cq-generate", json=body)
    refined = client.post("/api/v1/indexing/cq-refine", json=body)
    regenerated = client.post("/api/v1/indexing/cq-regenerate", json=body)
    promoted = client.post("/api/v1/indexing/cq-promote", json=body)

    for response in (created, extracted, generated, refined, regenerated, promoted):
        assert response.status_code == HTTPStatus.OK, f"got {response.status_code}"
    assert generated.json()["drafts"] == 1, f"got {generated.json()}"
    assert refined.json()["accepted"] == len(CHECK_ORDER), f"got {refined.json()}"
    assert regenerated.json()["regenerated"] == 0, f"got {regenerated.json()}"
    assert len(promoted.json()["cq_ids"]) == 1, f"got {promoted.json()}"


def test_review_tree_lists_paragraphs_drafts_reviews_and_final_flags(store: Store) -> None:
    client = client_for(store, clean_chat())
    created = client.post("/api/v1/indexing/documents", files=FILE).json()
    body = {"document_id": created["document_id"]}
    client.post("/api/v1/indexing/paragraph-extract", json=body)
    client.post("/api/v1/indexing/cq-generate", json=body)
    client.post("/api/v1/indexing/cq-refine", json=body)

    response = client.get(f"/api/v1/review/documents/{created['document_id']}")

    draft = response.json()["paragraphs"][0]["drafts"][0]
    assert draft["final"] is True, f"got {draft}"
    assert len(draft["reviews"]) == len(CHECK_ORDER), f"got {draft}"


def test_post_reviews_appends_rows_and_returns_ids(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    client = client_for(store, scripted_chat())
    review = {
        "draft_id": str(draft.draft_id),
        "reviewer": REVIEWER_HUMAN,
        "action": ACTION_ACCEPT,
        "feedback": "",
    }

    response = client.post(f"/api/v1/review/documents/{document_id}/reviews", json=[review])

    assert response.status_code == HTTPStatus.OK, f"status was {response.status_code}"
    assert len(response.json()["review_ids"]) == 1, f"got {response.json()}"
    stored = store.reviews(document_id)
    assert [str(r.review_id) for r in stored] == response.json()["review_ids"], f"got {stored}"


def test_post_reviews_returns_404_for_a_draft_of_another_document(store: Store) -> None:
    first_id = document_with(store, ("A.",))
    second_id = document_with(store, ("B.",))
    foreign = draft_on(store, first_id)
    client = client_for(store, scripted_chat())
    review = {"draft_id": str(foreign.draft_id), "reviewer": REVIEWER_HUMAN, "action": "accept"}

    response = client.post(f"/api/v1/review/documents/{second_id}/reviews", json=[review])

    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"


def test_post_reviews_rejects_an_empty_action(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    client = client_for(store, scripted_chat())
    review = {"draft_id": str(draft.draft_id), "reviewer": REVIEWER_HUMAN, "action": ""}

    response = client.post(f"/api/v1/review/documents/{document_id}/reviews", json=[review])

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, f"got {response.status_code}"


def test_review_tree_returns_404_for_an_unknown_document(store: Store) -> None:
    client = client_for(store, scripted_chat())

    response = client.get(f"/api/v1/review/documents/{uuid.uuid4()}")

    assert response.status_code == HTTPStatus.NOT_FOUND, f"status was {response.status_code}"


def test_llm_parse_failure_maps_to_bad_gateway(store: Store) -> None:
    message = "generate returned no parseable object"
    client = client_for(store, scripted_chat(generate=[CQLLMError(message)]))
    created = client.post("/api/v1/indexing/documents", files=FILE).json()
    body = {"document_id": created["document_id"]}
    client.post("/api/v1/indexing/paragraph-extract", json=body)

    response = client.post("/api/v1/indexing/cq-generate", json=body)

    assert response.status_code == HTTPStatus.BAD_GATEWAY, f"status was {response.status_code}"
    detail = "cq-generate: 1 of 1 units failed; see the service log"
    assert response.json()["detail"] == detail, f"got {response.json()}"


def generate_without_store(_document_id: uuid.UUID, services: Services) -> list[QAPair]:
    """Stands in for generate_drafts: the model call of one stage, without the database."""
    return generate_cqs(SourceParagraph(heading_path=[], text="A."), services.chat)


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
    monkeypatch.setattr("app.api.routes.indexing.generate_drafts", generate_without_store)
    chat = scripted_chat(generate=[error])
    client = client_for(Store(conninfo=""), chat)

    response = client.post("/api/v1/indexing/cq-generate", json={"document_id": str(uuid.uuid4())})

    assert response.status_code == status, f"status was {response.status_code}"
    assert isinstance(response.json()["detail"], str), f"got {response.json()}"
    assert len(chat.calls) == 1, "a model error was asked again"


def test_no_text_blocks_maps_to_unprocessable_entity(store: Store) -> None:
    services = Services(store=store, chat=scripted_chat(), extractor=no_text_extractor)
    client = TestClient(create_app(services))
    created = client.post("/api/v1/indexing/documents", files=FILE).json()

    response = client.post(
        "/api/v1/indexing/paragraph-extract", json={"document_id": created["document_id"]}
    )

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, f"got {response.status_code}"


def test_second_review_gate_promotes_only_accepted_regenerated_drafts(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    store.add_reviews(
        [
            NewReview(draft_id=draft.draft_id, reviewer=reviewer, action=ACTION_ACCEPT)
            for reviewer in CHECK_ORDER
        ]
    )
    store.add_reviews(
        [NewReview(draft_id=draft.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_REWRITE)]
    )
    chat = scripted_chat(rewrite=[QAPair(question=FIXED, answer="40 km")])
    client = client_for(store, chat)
    body = {"document_id": str(document_id)}

    client.post("/api/v1/indexing/cq-regenerate", json=body)
    regenerated = next(d for d in store.drafts(document_id) if d.review_id is not None)
    client.post(
        f"/api/v1/review/documents/{document_id}/reviews",
        json=[
            {
                "draft_id": str(regenerated.draft_id),
                "reviewer": REVIEWER_HUMAN,
                "action": ACTION_ACCEPT,
                "feedback": "",
            }
        ],
    )
    promoted = client.post("/api/v1/indexing/cq-promote", json=body)

    assert promoted.json()["cq_ids"] == [str(regenerated.draft_id)], f"got {promoted.json()}"

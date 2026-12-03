import uuid
from concurrent.futures import Future

import httpx2
import openai
import psycopg
import pytest
from app_factory import (
    MAIN_BATTLE_AREA,
    MISATTACHED,
    SECURITY_ZONE,
    document_with,
    document_with_drafts,
    services_with,
)
from fake_chat import (
    ACCEPT_OUTPUT,
    BE_KEY_OUTPUT,
    COVERING_FORCE,
    COVERING_TEXT,
    NO_VERDICT_OUTPUT,
    PARAGRAPH_NUMBER,
    REFERENCE_SPANS,
    REFERENCES_TEXT,
    REJECT_OUTPUT,
    paragraph_chat,
    triple_chat,
    triple_key,
    triples_json,
)
from langchain_core.exceptions import ModelConnectionError, ModelTimeoutError
from openai.types.chat import ChatCompletion

from app.config import ACTION_ACCEPT, ACTION_REJECT, REVIEWER_GROUNDED
from app.errors import NotFoundError, StageFailedError
from app.stage import FanOut, collect, map_document, promote_document, review_document
from app.store import Store
from terminologizer.errors import TripleMapLLMError
from terminologizer.models import GroundedVerdict, Triple

FIRST = "The security zone is a geographical area."
SECOND = "The main battle area extends from the FEBA."
NO_TRIPLES = '{"triples": []}'
# Enough queued work that a cancelled queue is visible however fast one worker runs.
LATER_COUNT = 20


def test_map_document_maps_every_paragraph(store: Store) -> None:
    document_id = document_with(store, (FIRST, SECOND))
    chat = paragraph_chat(
        {FIRST: [triples_json(SECURITY_ZONE)], SECOND: [triples_json(MAIN_BATTLE_AREA)]}
    )
    result = map_document(document_id, services_with(store, chat))
    assert result.paragraphs == len((FIRST, SECOND)), f"paragraphs was {result.paragraphs}"
    assert result.triples == len([SECURITY_ZONE, MAIN_BATTLE_AREA]), f"triples {result.triples}"
    subjects = [row.subject for row in store.drafts(document_id)]
    assert subjects == [SECURITY_ZONE.subject, MAIN_BATTLE_AREA.subject], f"subjects {subjects}"
    assert chat.exhausted(), "a scripted response was never requested"


def test_map_document_skips_paragraphs_that_have_triples(store: Store) -> None:
    document_id = document_with(store, (FIRST, SECOND))
    first_chat = paragraph_chat(
        {FIRST: [triples_json(SECURITY_ZONE)], SECOND: [triples_json(MAIN_BATTLE_AREA)]}
    )
    map_document(document_id, services_with(store, first_chat))
    second_chat = paragraph_chat({})
    result = map_document(document_id, services_with(store, second_chat))
    assert result.paragraphs == 0, f"second run mapped {result.paragraphs} paragraphs"
    assert result.triples == 0, f"second run stored {result.triples} triples"
    assert second_chat.calls == [], f"second run called the model: {second_chat.calls}"


def test_map_document_calls_a_zero_triple_paragraph_again(store: Store) -> None:
    document_id = document_with(store, (FIRST,))
    runs = (NO_TRIPLES, NO_TRIPLES)
    chat = paragraph_chat({FIRST: list(runs)})
    results = [map_document(document_id, services_with(store, chat)) for _ in runs]
    assert all(result.paragraphs == 1 for result in results), f"paragraphs were {results}"
    assert all(result.triples == 0 for result in results), f"triples were {results}"
    assert chat.exhausted(), "the paragraph was not mapped on both runs"


def test_map_document_stores_annotation_and_unmapped(store: Store) -> None:
    document_id = document_with(store, (COVERING_TEXT,))
    chat = paragraph_chat(
        {COVERING_TEXT: [triples_json(COVERING_FORCE, unmapped=(PARAGRAPH_NUMBER,))]}
    )
    result = map_document(document_id, services_with(store, chat))
    assert result.triples == len([COVERING_FORCE]), f"triples was {result.triples}"
    annotations = [row.annotation for row in store.drafts(document_id)]
    assert annotations == [COVERING_FORCE.annotation], f"annotations were {annotations}"
    spans = [row.span for row in store.unmapped(document_id)]
    assert spans == [PARAGRAPH_NUMBER], f"spans were {spans}"
    assert chat.exhausted(), "a scripted response was never requested"


def test_map_document_skips_a_paragraph_with_only_unmapped_spans(store: Store) -> None:
    document_id = document_with(store, (REFERENCES_TEXT,))
    first_chat = paragraph_chat({REFERENCES_TEXT: [triples_json(unmapped=REFERENCE_SPANS)]})
    first = map_document(document_id, services_with(store, first_chat))
    assert first.paragraphs == len((REFERENCES_TEXT,)), f"paragraphs was {first.paragraphs}"
    assert first.triples == 0, f"triples was {first.triples}"
    second_chat = paragraph_chat({})
    second = map_document(document_id, services_with(store, second_chat))
    assert second.paragraphs == 0, f"second run mapped {second.paragraphs} paragraphs"
    assert second_chat.calls == [], f"second run called the model: {second_chat.calls}"
    spans = store.unmapped(document_id)
    assert len(spans) == len(REFERENCE_SPANS), f"spans were {spans}"


def test_map_document_keeps_finished_paragraphs_when_one_fails(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One worker and a queue of later paragraphs: Executor.map would cancel the queue on the
    # first error, submit lets every queued paragraph finish and stay stored.
    monkeypatch.setattr("app.stage.TRIPLE_MAP_CONCURRENCY", 1)
    later = tuple(f"Paragraph {index} extends from the FEBA." for index in range(LATER_COUNT))
    document_id = document_with(store, (FIRST, *later))
    scripts: dict[str, list[str | Exception]] = {FIRST: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]}
    scripts.update({text: [triples_json(MAIN_BATTLE_AREA)] for text in later})
    chat = paragraph_chat(scripts)
    result = map_document(document_id, services_with(store, chat))
    assert result.failed == 1, f"result was {result}"
    subjects = [row.subject for row in store.drafts(document_id)]
    assert subjects == [MAIN_BATTLE_AREA.subject] * LATER_COUNT, f"stored subjects {subjects}"
    assert chat.exhausted(), "a queued paragraph was cancelled instead of finishing"


def test_map_document_rerun_maps_only_the_failed_paragraph(store: Store) -> None:
    document_id = document_with(store, (FIRST, SECOND))
    failing = paragraph_chat(
        {FIRST: [BE_KEY_OUTPUT, BE_KEY_OUTPUT], SECOND: [triples_json(MAIN_BATTLE_AREA)]}
    )
    with pytest.raises(StageFailedError, match="triple-map: 1 of 2 units failed"):
        map_document(document_id, services_with(store, failing))
    rerun = paragraph_chat({FIRST: [triples_json(SECURITY_ZONE)]})
    result = map_document(document_id, services_with(store, rerun))
    assert result.paragraphs == 1, f"rerun mapped {result.paragraphs} paragraphs"
    assert rerun.calls_for(SECOND) == [], "rerun called the model for the finished paragraph"
    subjects = [row.subject for row in store.drafts(document_id)]
    assert subjects == [SECURITY_ZONE.subject, MAIN_BATTLE_AREA.subject], f"subjects {subjects}"


def test_map_document_rerun_judges_the_failed_paragraph_against_the_document(
    store: Store,
) -> None:
    # Issue #20: the rerun only retries the failed paragraph, so 1 of 1 submitted must not trip.
    later = tuple(f"Paragraph {index} extends from the FEBA." for index in range(LATER_COUNT))
    document_id = document_with(store, (FIRST, *later))
    scripts: dict[str, list[str | Exception]] = {FIRST: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]}
    scripts.update({text: [triples_json(MAIN_BATTLE_AREA)] for text in later})
    first = map_document(document_id, services_with(store, paragraph_chat(scripts)))
    assert first.failed == 1, f"first run was {first}"
    rerun = paragraph_chat({FIRST: [BE_KEY_OUTPUT, BE_KEY_OUTPUT]})
    result = map_document(document_id, services_with(store, rerun))
    assert (result.paragraphs, result.failed) == (1, 1), f"rerun was {result}"
    assert len(store.drafts(document_id)) == LATER_COUNT, "the rerun changed the stored drafts"


def test_map_document_raises_not_found_without_paragraphs(store: Store) -> None:
    with pytest.raises(NotFoundError, match="has no paragraphs"):
        map_document(uuid.uuid4(), services_with(store, paragraph_chat({})))


ACCEPT_REASON = GroundedVerdict.model_validate_json(ACCEPT_OUTPUT).reason
REJECT_REASON = GroundedVerdict.model_validate_json(REJECT_OUTPUT).reason


def test_review_document_checks_every_draft(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    chat = triple_chat(
        {triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT], triple_key(MISATTACHED): [REJECT_OUTPUT]}
    )
    result = review_document(document_id, services_with(store, chat))
    assert (result.accepted, result.rejected) == (1, 1), f"result was {result}"
    drafts = store.drafts(document_id)
    stored = {
        review.draft_id: (review.reviewer, review.action, review.feedback)
        for review in store.reviews(document_id)
    }
    expected = {
        drafts[0].draft_id: (REVIEWER_GROUNDED, ACTION_ACCEPT, ACCEPT_REASON),
        drafts[1].draft_id: (REVIEWER_GROUNDED, ACTION_REJECT, REJECT_REASON),
    }
    assert stored == expected, f"reviews were {stored}"
    assert chat.exhausted(), "a scripted response was never requested"


def test_review_document_rerun_checks_nothing(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    first = triple_chat(
        {triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT], triple_key(MISATTACHED): [REJECT_OUTPUT]}
    )
    review_document(document_id, services_with(store, first))
    stored = len(store.reviews(document_id))
    rerun = triple_chat({})
    result = review_document(document_id, services_with(store, rerun))
    assert (result.accepted, result.rejected) == (0, 0), f"result was {result}"
    assert rerun.calls == [], f"rerun called the model: {rerun.calls}"
    assert len(store.reviews(document_id)) == stored, "rerun added reviews"


def test_review_document_rerun_checks_only_the_failed_draft(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    failing = triple_chat(
        {
            triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT],
            triple_key(MISATTACHED): [NO_VERDICT_OUTPUT, NO_VERDICT_OUTPUT],
        }
    )
    with pytest.raises(StageFailedError, match="triple-review: 1 of 2 units failed"):
        review_document(document_id, services_with(store, failing))
    assert len(store.reviews(document_id)) == len([SECURITY_ZONE]), "finished check not stored"
    rerun = triple_chat({triple_key(MISATTACHED): [REJECT_OUTPUT]})
    result = review_document(document_id, services_with(store, rerun))
    assert (result.accepted, result.rejected) == (0, 1), f"result was {result}"
    assert rerun.calls_for(triple_key(SECURITY_ZONE)) == [], "rerun checked the finished draft"


def test_review_document_keeps_finished_checks_when_one_fails(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.stage.TRIPLE_CHECK_CONCURRENCY", 1)
    later = [
        Triple(subject=f"area {index}", predicate="extend from", object="FEBA")
        for index in range(LATER_COUNT)
    ]
    document_id = document_with_drafts(store, [MISATTACHED, *later])
    scripts: dict[str, list[str | Exception]] = {
        triple_key(MISATTACHED): [NO_VERDICT_OUTPUT, NO_VERDICT_OUTPUT]
    }
    scripts.update({triple_key(item): [ACCEPT_OUTPUT] for item in later})
    chat = triple_chat(scripts)
    result = review_document(document_id, services_with(store, chat))
    assert result.failed == 1, f"result was {result}"
    assert len(store.reviews(document_id)) == LATER_COUNT, "later checks were not stored"
    assert chat.exhausted(), "a queued check was cancelled instead of finishing"


def test_review_document_without_drafts_checks_nothing(store: Store) -> None:
    document_id = document_with(store, (FIRST,))
    chat = triple_chat({})
    result = review_document(document_id, services_with(store, chat))
    assert (result.accepted, result.rejected) == (0, 0), f"result was {result}"
    assert chat.calls == [], f"the model was called: {chat.calls}"


def test_review_document_raises_not_found_without_paragraphs(store: Store) -> None:
    with pytest.raises(NotFoundError, match="has no paragraphs"):
        review_document(uuid.uuid4(), services_with(store, triple_chat({})))


def test_map_document_skips_a_paragraph_whose_drafts_were_rejected(store: Store) -> None:
    document_id = document_with(store, (FIRST,))
    mapping = paragraph_chat({FIRST: [triples_json(SECURITY_ZONE)]})
    map_document(document_id, services_with(store, mapping))
    checking = triple_chat({triple_key(SECURITY_ZONE): [REJECT_OUTPUT]})
    review_document(document_id, services_with(store, checking))
    rerun = paragraph_chat({})
    result = map_document(document_id, services_with(store, rerun))
    assert result.paragraphs == 0, f"rerun mapped {result.paragraphs} paragraphs"
    assert rerun.calls == [], f"rerun called the mapping model: {rerun.calls}"


def test_promote_document_copies_only_accepted_drafts(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MISATTACHED])
    chat = triple_chat(
        {triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT], triple_key(MISATTACHED): [REJECT_OUTPUT]}
    )
    services = services_with(store, chat)
    review_document(document_id, services)
    result = promote_document(document_id, services)
    accepted = store.drafts(document_id)[0]
    products = [row.triple_id for row in store.products(document_id)]
    assert result.triples == len(products), f"response said {result.triples}, stored {products}"
    assert products == [accepted.draft_id], f"products were {products}"


def test_promote_document_keeps_the_annotation(store: Store) -> None:
    document_id = document_with_drafts(store, [COVERING_FORCE])
    chat = triple_chat({triple_key(COVERING_FORCE): [ACCEPT_OUTPUT]})
    services = services_with(store, chat)
    review_document(document_id, services)
    promote_document(document_id, services)
    annotations = [row.annotation for row in store.products(document_id)]
    assert annotations == [COVERING_FORCE.annotation], f"annotations were {annotations}"


def test_promote_document_rerun_keeps_the_same_products(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MAIN_BATTLE_AREA])
    chat = triple_chat(
        {
            triple_key(SECURITY_ZONE): [ACCEPT_OUTPUT],
            triple_key(MAIN_BATTLE_AREA): [ACCEPT_OUTPUT],
        }
    )
    services = services_with(store, chat)
    review_document(document_id, services)
    first = promote_document(document_id, services)
    rerun = promote_document(document_id, services)
    assert rerun == first, f"responses were {first} then {rerun}"
    assert len(store.products(document_id)) == first.triples, "rerun changed the products"


def test_promote_document_before_review_promotes_nothing(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    result = promote_document(document_id, services_with(store, triple_chat({})))
    assert result.triples == 0, f"promoted {result.triples} unreviewed drafts"


def test_promote_document_raises_not_found_without_paragraphs(store: Store) -> None:
    with pytest.raises(NotFoundError, match="has no paragraphs"):
        promote_document(uuid.uuid4(), services_with(store, triple_chat({})))


LLM_URL = "http://litellm.test/v1/chat/completions"


def finished(value: int) -> Future[int]:
    future: Future[int] = Future()
    future.set_result(value)
    return future


def failing(error: Exception) -> Future[int]:
    future: Future[int] = Future()
    future.set_exception(error)
    return future


def test_collect_leaves_out_and_logs_the_failed_units(caplog: pytest.LogCaptureFixture) -> None:
    futures = {
        finished(1): "a",
        failing(ModelTimeoutError("model call timed out")): "b",
        finished(2): "c",
        finished(3): "d",
    }
    results, failed = collect(FanOut("triple-map", len(futures)), futures)
    assert results == [1, 2, 3], f"results were {results}"
    assert failed == ["b"], f"failed were {failed}"
    assert "triple-map: unit b failed: model call timed out" in caplog.text, caplog.text


def test_collect_counts_an_answer_cut_at_max_tokens_as_a_failed_unit() -> None:
    cut = openai.LengthFinishReasonError(completion=ChatCompletion.model_construct(usage=None))
    futures = {finished(1): "a", failing(cut): "b", finished(2): "c", finished(3): "d"}
    _, failed = collect(FanOut("concept-support", len(futures)), futures)
    assert failed == ["b"], f"failed were {failed}"


def test_collect_allows_exactly_30_percent_failed() -> None:
    errors = [ModelConnectionError("unreachable")] * 3
    futures = {failing(error): str(n) for n, error in enumerate(errors)}
    futures.update({finished(n): f"ok{n}" for n in range(7)})
    _, failed = collect(FanOut("triple-map", len(futures)), futures)
    assert failed == ["0", "1", "2"], f"failed were {failed}"


def test_collect_stops_the_stage_above_30_percent_failed() -> None:
    futures = {
        failing(TripleMapLLMError("map_triples returned no parseable object")): "a",
        failing(openai.APIError("server error", httpx2.Request("POST", LLM_URL), body=None)): "b",
        finished(1): "c",
        finished(2): "d",
        finished(3): "e",
    }
    with pytest.raises(StageFailedError, match="triple-map: 2 of 5 units failed"):
        collect(FanOut("triple-map", len(futures)), futures)


def test_collect_judges_a_rerun_against_the_whole_document() -> None:
    # Only the two paragraphs that failed before are retried; 741 others are already stored.
    futures = {
        failing(ModelConnectionError("unreachable")): "a",
        failing(ModelConnectionError("unreachable")): "b",
    }
    _, failed = collect(FanOut("triple-map", 743), futures)
    assert failed == ["a", "b"], f"failed were {failed}"


def test_collect_lets_other_errors_stop_the_stage() -> None:
    futures = {finished(1): "a", failing(KeyError("draft")): "b"}
    with pytest.raises(KeyError):
        collect(FanOut("triple-map", len(futures)), futures)


def test_collect_propagates_not_found_unchanged() -> None:
    futures = {finished(1): "a", failing(NotFoundError("document x has no paragraphs")): "b"}
    with pytest.raises(NotFoundError, match="has no paragraphs"):
        collect(FanOut("triple-map", len(futures)), futures)


def test_collect_propagates_a_database_error_unchanged() -> None:
    futures = {finished(1): "a", failing(psycopg.OperationalError("connection lost")): "b"}
    with pytest.raises(psycopg.OperationalError, match="connection lost"):
        collect(FanOut("triple-map", len(futures)), futures)

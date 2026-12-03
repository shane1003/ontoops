import hashlib
import uuid
from concurrent.futures import Future
from unittest.mock import MagicMock

import openai
import pytest
from app_factory import (
    SAMPLE_ANSWER,
    SAMPLE_PDF,
    SAMPLE_QUESTION,
    RecordingExtractor,
    document_with,
    draft_on,
    services_with,
)
from langchain_core.exceptions import ModelConnectionError, ModelTimeoutError
from openai.types.chat import ChatCompletion
from scripted_chat import fails, generated, passes, scripted_chat, split_into

from app import stages
from app.config import (
    ACTION_ACCEPT,
    ACTION_NOTE,
    ACTION_REANSWER,
    ACTION_REJECT,
    ACTION_REWRITE,
    CHECK_ORDER,
    REVIEWER_HUMAN,
    REVIEWER_ILL_POSED,
)
from app.errors import EmptyUploadError, NotFoundError, StageFailedError
from app.ledger import final_drafts
from app.models import (
    DocumentUpload,
    DraftRow,
    NewDocument,
    NewDraft,
    NewReview,
    ReviewSubmission,
)
from app.services import Services
from app.stages import (
    FanOut,
    append_reviews,
    collect,
    extract_paragraphs,
    generate_drafts,
    load_ledger,
    promote_drafts,
    refine_drafts,
    regenerate_drafts,
    register_document,
    review_tree,
)
from app.store import Store
from cq_generator.errors import CQLLMError
from cq_generator.models import QAPair, ReanswerResult, Rephrased

REASON = "'its' has no antecedent"
FIXED = "What is the maximum firing range of the K9 howitzer?"
P = QAPair(question=SAMPLE_QUESTION, answer=SAMPLE_ANSWER)
FIRST = QAPair(question="What is the name of the K9?", answer="K9 Thunder")
SECOND = QAPair(question="What is the caliber of the K9?", answer="155 mm")
PAIR_COUNT = 2
TEXTS = ("A.", "B.")


def accept_checks(store: Store, draft: DraftRow) -> list[uuid.UUID]:
    reviews = [
        NewReview(draft_id=draft.draft_id, reviewer=reviewer, action=ACTION_ACCEPT)
        for reviewer in CHECK_ORDER
    ]
    return store.add_reviews(reviews)


def final_questions(store: Store, document_id: uuid.UUID) -> list[str]:
    return [draft.question for draft in final_drafts(load_ledger(document_id, store))]


def test_register_document_stores_name_sha256_and_pdf(store: Store) -> None:
    services = services_with(store, scripted_chat())

    created = register_document(DocumentUpload(name="a.pdf", pdf=SAMPLE_PDF), services)

    expected = hashlib.sha256(SAMPLE_PDF).hexdigest()
    assert created.sha256 == expected, f"sha256 was {created.sha256}"
    assert store.document_pdf(created.document_id) == SAMPLE_PDF, "stored PDF differs"


def test_register_document_makes_a_new_row_for_the_same_pdf(store: Store) -> None:
    services = services_with(store, scripted_chat())
    upload = DocumentUpload(name="a.pdf", pdf=SAMPLE_PDF)

    first = register_document(upload, services)
    second = register_document(upload, services)

    assert first.document_id != second.document_id, "the same id was returned twice"


def test_register_document_rejects_an_empty_pdf(store: Store) -> None:
    services = services_with(store, scripted_chat())

    with pytest.raises(EmptyUploadError):
        register_document(DocumentUpload(name="a.pdf", pdf=b""), services)


def test_extract_paragraphs_stores_the_extractor_output(store: Store) -> None:
    services = services_with(store, scripted_chat())
    created = register_document(DocumentUpload(name="a.pdf", pdf=SAMPLE_PDF), services)

    result = extract_paragraphs(created.document_id, services)

    assert result.paragraphs == 1, f"got {result}"
    texts = [row.text for row in store.paragraphs(created.document_id)]
    assert texts == ["Extracted paragraph."], f"got {texts}"


def test_extract_paragraphs_does_nothing_when_paragraphs_exist(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    extractor = RecordingExtractor()
    services = Services(store=store, chat=scripted_chat(), extractor=extractor)

    result = extract_paragraphs(document_id, services)

    assert extractor.calls == [], f"extractor was called: {extractor.calls}"
    assert result.paragraphs == 1, f"got {result}"


def test_extract_paragraphs_does_not_read_the_pdf_when_paragraphs_exist(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = document_with(store, ("A.",))
    pdf_read = MagicMock(return_value=SAMPLE_PDF)
    monkeypatch.setattr(Store, "document_pdf", pdf_read)

    extract_paragraphs(document_id, services_with(store, scripted_chat()))

    assert pdf_read.call_count == 0, f"PDF was read: {pdf_read.call_args_list}"


def test_extract_paragraphs_rejects_an_unknown_document(store: Store) -> None:
    services = services_with(store, scripted_chat())

    with pytest.raises(NotFoundError, match="does not exist"):
        extract_paragraphs(uuid.uuid4(), services)


def test_generate_drafts_makes_one_call_per_paragraph(store: Store) -> None:
    document_id = document_with(store, TEXTS)
    chat = scripted_chat(generate=[generated(P), generated(P)])

    result = generate_drafts(document_id, services_with(store, chat))

    assert result.paragraphs == len(TEXTS), f"got {result}"
    assert result.drafts == len(TEXTS), f"got {result}"
    assert chat.exhausted(), "not every scripted answer was used"


def test_generate_drafts_skips_paragraphs_that_already_have_drafts(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat()

    result = generate_drafts(document_id, services_with(store, chat))

    assert result.paragraphs == 0, f"got {result}"
    assert result.drafts == 0, f"got {result}"
    assert chat.calls == [], f"LLM was called: {chat.calls}"


def test_generate_drafts_requires_paragraphs(store: Store) -> None:
    document_id = store.add_document(NewDocument(name="a.pdf", sha256="abc", pdf=SAMPLE_PDF))

    with pytest.raises(NotFoundError, match="no paragraphs"):
        generate_drafts(document_id, services_with(store, scripted_chat()))


def test_refine_writes_three_accepts_for_a_clean_draft(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    chat = scripted_chat(**{name: [passes()] for name in CHECK_ORDER})

    result = refine_drafts(document_id, services_with(store, chat))

    assert result.accepted == len(CHECK_ORDER), f"got {result}"
    assert result.waves == len(CHECK_ORDER), f"got {result}"
    final = [item.draft_id for item in final_drafts(load_ledger(document_id, store))]
    assert draft.draft_id in final, f"final drafts were {final}"


def test_refine_rephrases_an_ill_posed_draft_and_rechecks_the_child(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[fails(REASON), passes()],
        rephrase=[Rephrased(question=FIXED, answer=None)],
        check_composite_question=[passes()],
        check_composite_answer=[passes()],
    )

    result = refine_drafts(document_id, services_with(store, chat))

    reviews = store.reviews(document_id)
    rejections = [r for r in reviews if r.draft_id == draft.draft_id]
    assert [(r.action, r.feedback) for r in rejections] == [(ACTION_REJECT, REASON)], (
        f"got {rejections}"
    )
    children = [d for d in store.drafts(document_id) if d.review_id is not None]
    assert len(children) == 1, f"got {children}"
    assert children[0].question == FIXED, f"question was {children[0].question!r}"
    assert children[0].answer == SAMPLE_ANSWER, f"answer was {children[0].answer!r}"
    assert children[0].review_id == rejections[0].review_id, "child is not linked to the reject"
    final = [item.draft_id for item in final_drafts(load_ledger(document_id, store))]
    assert final == [children[0].draft_id], f"final drafts were {final}"
    assert result.children == 1, f"got {result}"
    assert result.dropped == 0, f"got {result}"
    assert chat.exhausted(), "not every scripted answer was used"


def test_refine_drops_an_ill_posed_draft_the_model_cannot_fix(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[fails(REASON)], rephrase=[Rephrased(question=None, answer=None)]
    )

    result = refine_drafts(document_id, services_with(store, chat))

    rejections = [r for r in store.reviews(document_id) if r.action == ACTION_REJECT]
    assert len(rejections) == 1, f"got {rejections}"
    assert all(d.review_id is None for d in store.drafts(document_id)), "a child was written"
    assert result.dropped == 1, f"got {result}"
    assert final_questions(store, document_id) == [], "a dropped draft must not be final"


def test_refine_splits_a_composite_question_into_children(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[passes(), passes(), passes()],
        check_composite_question=[fails("two things"), passes(), passes()],
        split=[split_into(FIRST, SECOND)],
        check_composite_answer=[passes(), passes()],
    )

    result = refine_drafts(document_id, services_with(store, chat))

    assert result.children == PAIR_COUNT, f"got {result}"
    questions = set(final_questions(store, document_id))
    assert questions == {FIRST.question, SECOND.question}, f"got {questions}"
    assert chat.exhausted(), "not every scripted answer was used"


def test_refine_drops_a_split_part_that_repeats_the_parent(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[passes(), passes()],
        check_composite_question=[fails("two things"), passes()],
        split=[split_into(P, FIRST)],
        check_composite_answer=[passes()],
    )

    result = refine_drafts(document_id, services_with(store, chat))

    assert result.children == 1, f"got {result}"
    questions = set(final_questions(store, document_id))
    assert questions == {FIRST.question}, f"got {questions}"
    assert chat.exhausted(), "not every scripted answer was used"


def test_refine_drops_a_rephrase_that_returns_to_an_ancestor(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[fails(REASON), fails(REASON)],
        rephrase=[
            Rephrased(question=FIXED, answer=None),
            Rephrased(question=SAMPLE_QUESTION, answer=None),
        ],
    )

    result = refine_drafts(document_id, services_with(store, chat))

    drafts = store.drafts(document_id)
    assert result.children == 1, f"got {result}"
    assert [d.question for d in drafts if d.review_id is not None] == [FIXED], f"got {drafts}"
    assert len([r for r in store.reviews(document_id) if r.action == ACTION_REJECT]) == len(
        drafts
    ), "each draft should carry one reject"
    assert result.dropped == 1, f"got {result}"
    assert final_questions(store, document_id) == [], "a dropped draft must not be final"
    assert chat.exhausted(), "not every scripted answer was used"


def test_refine_notes_a_composite_answer_without_blocking(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    chat = scripted_chat(
        check_ill_posed=[passes()],
        check_composite_question=[passes()],
        check_composite_answer=[fails("a list")],
    )

    result = refine_drafts(document_id, services_with(store, chat))

    notes = [r for r in store.reviews(document_id) if r.action == ACTION_NOTE]
    assert [r.feedback for r in notes] == ["a list"], f"got {notes}"
    assert result.noted == len(notes), f"got {result}"
    final = [item.draft_id for item in final_drafts(load_ledger(document_id, store))]
    assert final == [draft.draft_id], f"final drafts were {final}"


def test_refine_stops_repairing_at_the_round_limit(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stages, "MAX_REFINE_ROUNDS", 0)
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    chat = scripted_chat(check_ill_posed=[fails(REASON)])

    result = refine_drafts(document_id, services_with(store, chat))

    rejections = [r for r in store.reviews(document_id) if r.action == ACTION_REJECT]
    assert len(rejections) == 1, f"got {rejections}"
    assert all(d.review_id is None for d in store.drafts(document_id)), "a child was written"
    assert result.dropped == 1, f"got {result}"
    assert chat.exhausted(), "not every scripted answer was used"


def test_refine_resumes_from_the_first_missing_check(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    chat = scripted_chat(**{name: [passes()] for name in CHECK_ORDER[1:]})
    store.record_review(
        NewReview(draft_id=draft.draft_id, reviewer=REVIEWER_ILL_POSED, action=ACTION_ACCEPT), []
    )

    result = refine_drafts(document_id, services_with(store, chat))

    assert chat.calls_of(REVIEWER_ILL_POSED) == [], f"ill-posed was asked: {chat.calls}"
    assert result.checks == len(CHECK_ORDER) - 1, f"got {result}"


def test_refine_keeps_written_reviews_when_a_call_fails(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    failing = scripted_chat(
        check_ill_posed=[passes()],
        check_composite_question=[
            CQLLMError("check_composite_question returned no parseable object")
        ],
    )

    with pytest.raises(StageFailedError, match="cq-refine check: 1 of 1 units failed"):
        refine_drafts(document_id, services_with(store, failing))

    written = [(r.reviewer, r.action) for r in store.reviews(document_id)]
    assert written == [(REVIEWER_ILL_POSED, ACTION_ACCEPT)], f"got {written}"
    retry = scripted_chat(check_composite_question=[passes()], check_composite_answer=[passes()])
    refine_drafts(document_id, services_with(store, retry))
    assert len(final_questions(store, document_id)) == 1, "the draft did not become final"


def test_refine_ends_with_one_failed_draft_and_asks_it_again_on_a_rerun(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One worker makes the first draft take both bad answers.
    monkeypatch.setattr(stages, "CQ_CHECK_CONCURRENCY", 1)
    document_id = document_with(store, ("A.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    draft_ids = store.add_drafts(
        [
            NewDraft(paragraph_id=paragraph_id, question=f"Question {n}?", answer=f"Answer {n}.")
            for n in range(4)
        ]
    )
    bad = '{"defective": "maybe"}'
    chat = scripted_chat(
        check_ill_posed=[bad, bad, passes(), passes(), passes()],
        check_composite_question=[passes()] * 3,
        check_composite_answer=[passes()] * 3,
    )

    result = refine_drafts(document_id, services_with(store, chat))

    assert (result.failed, result.waves) == (1, 3), f"got {result}"
    reviewed = {review.draft_id for review in store.reviews(document_id)}
    assert reviewed == set(draft_ids[1:]), f"reviewed drafts were {reviewed}"
    rerun = scripted_chat(**{name: [passes()] for name in CHECK_ORDER})
    refine_drafts(document_id, services_with(store, rerun))
    assert len(rerun.calls_of(REVIEWER_ILL_POSED)) == 1, f"calls were {rerun.calls}"
    assert rerun.exhausted(), "not every scripted answer was used"


def test_refine_leaves_drafts_made_by_a_human_review_alone(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    accept_checks(store, draft)
    (rewrite_id,) = store.add_reviews(
        [NewReview(draft_id=draft.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_REWRITE)]
    )
    store.add_drafts(
        [
            NewDraft(
                paragraph_id=draft.paragraph_id,
                question=FIXED,
                answer=SAMPLE_ANSWER,
                review_id=rewrite_id,
            )
        ]
    )

    result = refine_drafts(document_id, services_with(store, scripted_chat()))

    assert result.checks == 0, f"got {result}"
    assert result.waves == 0, f"got {result}"


def test_regenerate_rewrites_and_reanswers_requested_drafts(store: Store) -> None:
    document_id = document_with(store, TEXTS)
    first_draft = draft_on(store, document_id)
    second_paragraph = store.paragraphs(document_id)[1]
    (second_id,) = store.add_drafts(
        [
            NewDraft(
                paragraph_id=second_paragraph.paragraph_id,
                question=SAMPLE_QUESTION,
                answer=SAMPLE_ANSWER,
            )
        ]
    )
    (rewrite_id,) = store.add_reviews(
        [
            NewReview(
                draft_id=first_draft.draft_id,
                reviewer=REVIEWER_HUMAN,
                action=ACTION_REWRITE,
                feedback="Name the weapon.",
            )
        ]
    )
    (reanswer_id,) = store.add_reviews(
        [NewReview(draft_id=second_id, reviewer=REVIEWER_HUMAN, action=ACTION_REANSWER)]
    )
    chat = scripted_chat(
        rewrite=[QAPair(question=FIXED, answer="40 km")],
        reanswer=[ReanswerResult(answer="up to 40 km")],
    )

    result = regenerate_drafts(document_id, services_with(store, chat))

    assert result.regenerated == PAIR_COUNT, f"got {result}"
    children = {d.review_id: d for d in store.drafts(document_id) if d.review_id is not None}
    assert set(children) == {rewrite_id, reanswer_id}, f"got {set(children)}"
    assert children[rewrite_id].question == FIXED, "rewrite child has the wrong question"
    assert children[reanswer_id].question == SAMPLE_QUESTION, "reanswer changed the question"
    assert children[reanswer_id].answer == "up to 40 km", "reanswer child has the wrong answer"


def test_regenerate_skips_reviews_that_already_have_a_child(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    (rewrite_id,) = store.add_reviews(
        [NewReview(draft_id=draft.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_REWRITE)]
    )
    store.add_drafts(
        [
            NewDraft(
                paragraph_id=draft.paragraph_id,
                question=FIXED,
                answer=SAMPLE_ANSWER,
                review_id=rewrite_id,
            )
        ]
    )

    result = regenerate_drafts(document_id, services_with(store, scripted_chat()))

    assert result.regenerated == 0, f"got {result}"


def test_promote_copies_final_drafts_once(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    accept_checks(store, draft)
    services = services_with(store, scripted_chat())

    first = promote_drafts(document_id, services)
    second = promote_drafts(document_id, services)

    assert first.cq_ids == [draft.draft_id], f"got {first.cq_ids}"
    assert second.cq_ids == [draft.draft_id], f"got {second.cq_ids}"


def test_promote_excludes_drafts_with_a_failing_review(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    accept_checks(store, draft)
    store.add_reviews([NewReview(draft_id=draft.draft_id, reviewer=REVIEWER_HUMAN, action="drop")])

    result = promote_drafts(document_id, services_with(store, scripted_chat()))

    assert result.cq_ids == [], f"got {result.cq_ids}"


def test_review_tree_marks_final_drafts(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft = draft_on(store, document_id)
    accept_checks(store, draft)
    store.add_drafts(
        [NewDraft(paragraph_id=draft.paragraph_id, question=FIXED, answer=SAMPLE_ANSWER)]
    )

    tree = review_tree(document_id, services_with(store, scripted_chat()))

    assert len(tree.paragraphs) == 1, f"got {tree.paragraphs}"
    nodes = tree.paragraphs[0].drafts
    assert [node.final for node in nodes] == [True, False], f"got {nodes}"
    assert len(nodes[0].reviews) == len(CHECK_ORDER), f"got {nodes[0].reviews}"


def test_append_reviews_rejects_a_draft_of_another_document(store: Store) -> None:
    first_id = document_with(store, ("A.",))
    second_id = document_with(store, ("B.",))
    foreign = draft_on(store, first_id)
    submission = ReviewSubmission(
        document_id=second_id,
        reviews=[
            NewReview(draft_id=foreign.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_ACCEPT)
        ],
    )

    with pytest.raises(NotFoundError, match="is not in document"):
        append_reviews(submission, services_with(store, scripted_chat()))

    assert store.reviews(first_id) == [], "a review was written"
    assert store.reviews(second_id) == [], "a review was written"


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

    results, failed = collect(FanOut("cq-generate", len(futures)), futures)

    assert results == [1, 2, 3], f"got {results}"
    assert failed == ["b"], f"got {failed}"
    assert "cq-generate: unit b failed: model call timed out" in caplog.text, caplog.text


def test_collect_counts_an_answer_cut_at_max_tokens_as_a_failed_unit() -> None:
    cut = openai.LengthFinishReasonError(completion=ChatCompletion.model_construct(usage=None))
    futures = {finished(1): "a", failing(cut): "b", finished(2): "c", finished(3): "d"}

    _, failed = collect(FanOut("cq-generate", len(futures)), futures)

    assert failed == ["b"], f"got {failed}"


def test_collect_stops_the_stage_above_30_percent_failed() -> None:
    futures = {
        failing(CQLLMError("generate returned no parseable object")): "a",
        failing(ModelConnectionError("unreachable")): "b",
        finished(1): "c",
        finished(2): "d",
        finished(3): "e",
    }

    with pytest.raises(StageFailedError, match="cq-generate: 2 of 5 units failed"):
        collect(FanOut("cq-generate", len(futures)), futures)


def test_collect_judges_a_rerun_against_the_whole_document() -> None:
    # Only the two paragraphs that failed before are retried; 741 others are already stored.
    futures = {
        failing(ModelConnectionError("unreachable")): "a",
        failing(ModelConnectionError("unreachable")): "b",
    }
    _, failed = collect(FanOut("cq-generate", 743), futures)
    assert failed == ["a", "b"], f"failed were {failed}"


def test_collect_lets_other_errors_stop_the_stage() -> None:
    futures = {finished(1): "a", failing(KeyError("draft")): "b"}

    with pytest.raises(KeyError):
        collect(FanOut("cq-generate", len(futures)), futures)


def test_collect_propagates_not_found_unchanged() -> None:
    futures = {finished(1): "a", failing(NotFoundError("document x has no paragraphs")): "b"}

    with pytest.raises(NotFoundError, match="has no paragraphs"):
        collect(FanOut("cq-generate", len(futures)), futures)

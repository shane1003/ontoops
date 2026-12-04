import uuid

import psycopg
import pytest
from app_factory import SAMPLE_ANSWER, SAMPLE_PDF, SAMPLE_QUESTION, document_with, draft_on

from app.config import ACTION_ACCEPT, ACTION_REJECT, REVIEWER_COMPOSITE_QUESTION, REVIEWER_HUMAN
from app.models import NewDocument, NewDraft, NewReview
from app.schema import create_schema
from app.store import Store
from cq_generator.models import QAPair

DRAFT_COUNT = 3
QUESTIONS = [f"q{index}" for index in range(DRAFT_COUNT)]


def test_create_schema_is_idempotent(store: Store) -> None:
    create_schema(store.conninfo)

    document_id = document_with(store, ("A.",))

    assert store.document_exists(document_id), (
        "the document was not created after a second schema run"
    )


def test_add_document_keeps_name_sha256_and_pdf(store: Store) -> None:
    document_id = store.add_document(NewDocument(name="a.pdf", sha256="abc", pdf=SAMPLE_PDF))

    assert store.document_exists(document_id), "document is missing"
    assert store.document_pdf(document_id) == SAMPLE_PDF, "stored PDF differs"


def test_document_pdf_is_none_for_an_unknown_document(store: Store) -> None:
    unknown = uuid.uuid4()

    assert store.document_pdf(unknown) is None, "an unknown document has no PDF"
    assert not store.document_exists(unknown), "an unknown document must not exist"


def test_paragraphs_keep_order_and_arrays(store: Store) -> None:
    document_id = document_with(store, ("First.", "Second."))

    paragraphs = store.paragraphs(document_id)

    assert [p.text for p in paragraphs] == ["First.", "Second."], f"got {paragraphs}"
    assert paragraphs[0].heading_path == ["Chapter 1"], f"path was {paragraphs[0].heading_path}"
    assert paragraphs[0].pages == [1], f"pages were {paragraphs[0].pages}"


def test_drafts_are_listed_in_insert_order(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id

    store.add_drafts(
        [NewDraft(paragraph_id=paragraph_id, question=q, answer=SAMPLE_ANSWER) for q in QUESTIONS]
    )

    questions = [draft.question for draft in store.drafts(document_id)]
    assert questions == QUESTIONS, f"got {questions}"


def test_record_review_writes_the_review_and_its_children(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    parent = draft_on(store, document_id)
    review = NewReview(
        draft_id=parent.draft_id,
        reviewer=REVIEWER_COMPOSITE_QUESTION,
        action=ACTION_REJECT,
        feedback="two things",
    )

    pairs = [QAPair(question="q1", answer="a1"), QAPair(question="q2", answer="a2")]

    review_id = store.record_review(review, pairs)

    reviews = store.reviews(document_id)
    assert [r.feedback for r in reviews] == ["two things"], f"got {reviews}"
    children = [draft for draft in store.drafts(document_id) if draft.review_id is not None]
    assert len(children) == len(pairs), f"got {children}"
    assert all(child.review_id == review_id for child in children), f"got {children}"
    assert all(child.paragraph_id == parent.paragraph_id for child in children), f"got {children}"


def test_record_review_writes_nothing_when_the_draft_is_unknown(store: Store) -> None:
    document_id = document_with(store, ("A.",))
    draft_on(store, document_id)
    drafts_before = len(store.drafts(document_id))
    review = NewReview(
        draft_id=uuid.uuid4(), reviewer=REVIEWER_COMPOSITE_QUESTION, action=ACTION_REJECT
    )

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        store.record_review(review, [QAPair(question="q1", answer="a1")])

    assert store.reviews(document_id) == [], "a review was written"
    assert len(store.drafts(document_id)) == drafts_before, "a child draft was written"


def test_reviews_are_listed_per_document(store: Store) -> None:
    first_id = document_with(store, ("A.",))
    second_id = document_with(store, ("B.",))
    first_draft = draft_on(store, first_id)
    second_draft = draft_on(store, second_id)
    first_review = NewReview(
        draft_id=first_draft.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_ACCEPT
    )
    second_review = NewReview(
        draft_id=second_draft.draft_id, reviewer=REVIEWER_HUMAN, action=ACTION_ACCEPT
    )
    (first_review_id,) = store.add_reviews([first_review])
    (second_review_id,) = store.add_reviews([second_review])

    assert [r.review_id for r in store.reviews(first_id)] == [first_review_id], "first document"
    assert [r.review_id for r in store.reviews(second_id)] == [second_review_id], "second document"


def test_add_products_is_idempotent_and_lists_by_paragraph_order(store: Store) -> None:
    document_id = document_with(store, ("A.", "B."))
    first_paragraph, second_paragraph = store.paragraphs(document_id)
    first_id, second_id = store.add_drafts(
        [
            NewDraft(
                paragraph_id=first_paragraph.paragraph_id,
                question=SAMPLE_QUESTION,
                answer=SAMPLE_ANSWER,
            ),
            NewDraft(
                paragraph_id=second_paragraph.paragraph_id,
                question=SAMPLE_QUESTION,
                answer=SAMPLE_ANSWER,
            ),
        ]
    )
    drafts = {draft.draft_id: draft for draft in store.drafts(document_id)}

    store.add_products([drafts[second_id], drafts[first_id]])
    store.add_products([drafts[second_id], drafts[first_id]])

    cq_ids = [product.cq_id for product in store.products(document_id)]
    assert cq_ids == [first_id, second_id], f"got {cq_ids}"

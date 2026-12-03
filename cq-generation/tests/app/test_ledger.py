import itertools
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel

from app.config import (
    ACTION_ACCEPT,
    ACTION_NOTE,
    ACTION_REANSWER,
    ACTION_REJECT,
    ACTION_REWRITE,
    REVIEWER_COMPOSITE_ANSWER,
    REVIEWER_COMPOSITE_QUESTION,
    REVIEWER_HUMAN,
    REVIEWER_ILL_POSED,
)
from app.ledger import (
    ancestors_of,
    dropped_reviews,
    final_drafts,
    index_ledger,
    is_final,
    next_check,
    refine_targets,
    regenerate_targets,
)
from app.models import DraftRow, ReviewRow

PARAGRAPH_ID = uuid.uuid4()
EPOCH = datetime.fromtimestamp(0, UTC)
CLOCK = itertools.count()


class Mark(BaseModel):
    reviewer: str
    action: str


ILL_POSED_ACCEPT = Mark(reviewer=REVIEWER_ILL_POSED, action=ACTION_ACCEPT)
ILL_POSED_REJECT = Mark(reviewer=REVIEWER_ILL_POSED, action=ACTION_REJECT)
QUESTION_ACCEPT = Mark(reviewer=REVIEWER_COMPOSITE_QUESTION, action=ACTION_ACCEPT)
QUESTION_REJECT = Mark(reviewer=REVIEWER_COMPOSITE_QUESTION, action=ACTION_REJECT)
ANSWER_ACCEPT = Mark(reviewer=REVIEWER_COMPOSITE_ANSWER, action=ACTION_ACCEPT)
ANSWER_NOTE = Mark(reviewer=REVIEWER_COMPOSITE_ANSWER, action=ACTION_NOTE)
HUMAN_ACCEPT = Mark(reviewer=REVIEWER_HUMAN, action=ACTION_ACCEPT)
HUMAN_REWRITE = Mark(reviewer=REVIEWER_HUMAN, action=ACTION_REWRITE)
HUMAN_REANSWER = Mark(reviewer=REVIEWER_HUMAN, action=ACTION_REANSWER)
HUMAN_DROP = Mark(reviewer=REVIEWER_HUMAN, action="drop")
HUMAN_REJECT = Mark(reviewer=REVIEWER_HUMAN, action=ACTION_REJECT)
UNKNOWN_APPROVE = Mark(reviewer=REVIEWER_HUMAN, action="approve")


def draft(made_by: ReviewRow | None = None) -> DraftRow:
    return DraftRow(
        draft_id=uuid.uuid4(),
        paragraph_id=PARAGRAPH_ID,
        question="q",
        answer="a",
        review_id=made_by.review_id if made_by else None,
        created_at=EPOCH + timedelta(microseconds=next(CLOCK)),
    )


def review(target: DraftRow, mark: Mark) -> ReviewRow:
    return ReviewRow(
        review_id=uuid.uuid4(),
        draft_id=target.draft_id,
        reviewer=mark.reviewer,
        action=mark.action,
        feedback="",
        created_at=EPOCH + timedelta(microseconds=next(CLOCK)),
    )


def passed(target: DraftRow) -> list[ReviewRow]:
    return [
        review(target, ILL_POSED_ACCEPT),
        review(target, QUESTION_ACCEPT),
        review(target, ANSWER_ACCEPT),
    ]


def test_ancestors_of_a_generated_draft_are_empty() -> None:
    generated = draft()

    result = ancestors_of(index_ledger([generated], []), generated.draft_id)

    assert result == [], f"got {result}"


def test_ancestors_list_the_parents_above_a_draft_nearest_first() -> None:
    d0 = draft()
    r0 = review(d0, ILL_POSED_REJECT)
    d1 = draft(r0)
    r1 = review(d1, QUESTION_REJECT)
    d2 = draft(r1)

    result = ancestors_of(index_ledger([d0, d1, d2], [r0, r1]), d2.draft_id)

    assert result == [d1, d0], f"got {result}"


def test_next_check_starts_with_ill_posed() -> None:
    fresh = draft()

    result = next_check(index_ledger([fresh], []), fresh.draft_id)

    assert result == REVIEWER_ILL_POSED, f"got {result!r}"


def test_next_check_follows_the_check_order() -> None:
    target = draft()

    result = next_check(index_ledger([target], [review(target, ILL_POSED_ACCEPT)]), target.draft_id)

    assert result == REVIEWER_COMPOSITE_QUESTION, f"got {result!r}"


def test_next_check_is_none_after_a_reject() -> None:
    target = draft()

    result = next_check(index_ledger([target], [review(target, ILL_POSED_REJECT)]), target.draft_id)

    assert result is None, f"got {result!r}"


def test_next_check_is_none_after_all_three_checks() -> None:
    target = draft()
    reviews = [
        review(target, ILL_POSED_ACCEPT),
        review(target, QUESTION_ACCEPT),
        review(target, ANSWER_NOTE),
    ]

    result = next_check(index_ledger([target], reviews), target.draft_id)

    assert result is None, f"got {result!r}"


def test_refine_targets_list_drafts_with_a_missing_check() -> None:
    a = draft()
    b = draft()

    targets = refine_targets(index_ledger([a, b], passed(b)))

    assert [t.draft.draft_id for t in targets] == [a.draft_id], f"got {targets}"
    assert targets[0].check == REVIEWER_ILL_POSED, f"check was {targets[0].check}"
    assert targets[0].ancestors == [], f"ancestors were {targets[0].ancestors}"


def test_refine_targets_include_repaired_children() -> None:
    d0 = draft()
    rejection = review(d0, ILL_POSED_REJECT)
    child = draft(rejection)

    targets = refine_targets(index_ledger([d0, child], [rejection]))

    assert [t.draft for t in targets] == [child], f"got {targets}"
    assert targets[0].ancestors == [d0], f"ancestors were {targets[0].ancestors}"


def test_refine_targets_skip_drafts_made_by_a_human_review() -> None:
    d0 = draft()
    reviews = [*passed(d0), review(d0, HUMAN_REWRITE)]
    child = draft(reviews[-1])

    targets = refine_targets(index_ledger([d0, child], reviews))

    assert targets == [], f"got {targets}"


def test_regenerate_targets_are_rewrite_and_reanswer_reviews_without_a_child() -> None:
    a = draft()
    b = draft()
    c = draft()
    rewrite = review(a, HUMAN_REWRITE)
    reanswer = review(b, HUMAN_REANSWER)
    dropped = review(c, HUMAN_DROP)

    targets = regenerate_targets(index_ledger([a, b, c], [rewrite, reanswer, dropped]))

    assert [t.review.review_id for t in targets] == [rewrite.review_id, reanswer.review_id], (
        f"got {targets}"
    )


def test_regenerate_targets_skip_reviews_with_a_child() -> None:
    a = draft()
    rewrite = review(a, HUMAN_REWRITE)
    child = draft(rewrite)

    targets = regenerate_targets(index_ledger([a, child], [rewrite]))

    assert targets == [], f"got {targets}"


def test_is_final_needs_at_least_one_review() -> None:
    assert not is_final([]), "a draft without reviews must not be final"


def test_is_final_accepts_accept_and_note() -> None:
    target = draft()
    reviews = [*passed(target)[:-1], review(target, ANSWER_NOTE)]

    assert is_final(reviews), f"reviews {reviews} should be final"


@pytest.mark.parametrize(
    "mark",
    [ILL_POSED_REJECT, HUMAN_DROP, HUMAN_REWRITE, HUMAN_REANSWER, HUMAN_REJECT, UNKNOWN_APPROVE],
)
def test_is_final_rejects_any_other_action(mark: Mark) -> None:
    target = draft()

    assert not is_final([*passed(target), review(target, mark)]), f"{mark} must block"


def test_final_drafts_keep_creation_order() -> None:
    a = draft()
    b = draft()
    c = draft()
    reviews = [*passed(a), *passed(b), *passed(c), review(c, HUMAN_DROP)]

    result = final_drafts(index_ledger([a, b, c], reviews))

    assert result == [a, b], f"got {result}"


def test_final_drafts_leave_out_a_draft_that_owes_a_check() -> None:
    checked = draft()
    owing = draft()
    reviews = [*passed(checked), review(owing, ILL_POSED_ACCEPT)]

    result = final_drafts(index_ledger([checked, owing], reviews))

    assert result == [checked], f"got {result}"


def test_dropped_reviews_are_rejects_without_children() -> None:
    a = draft()
    b = draft()
    lone = review(a, ILL_POSED_REJECT)
    split = review(b, QUESTION_REJECT)
    child = draft(split)

    result = dropped_reviews(index_ledger([a, b, child], [lone, split]))

    assert result == [lone], f"got {result}"

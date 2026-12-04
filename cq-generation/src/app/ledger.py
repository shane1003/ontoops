from uuid import UUID

from pydantic import BaseModel

from app.config import (
    ACTION_REJECT,
    CHECK_ORDER,
    PASSING_ACTIONS,
    REGENERATING_ACTIONS,
    REVIEWER_COMPOSITE_QUESTION,
    REVIEWER_HUMAN,
    REVIEWER_ILL_POSED,
)
from app.models import DraftRow, ReviewRow


class LedgerIndex(BaseModel):
    drafts: list[DraftRow]
    drafts_by_id: dict[UUID, DraftRow]
    reviews_by_id: dict[UUID, ReviewRow]
    reviews_by_draft: dict[UUID, list[ReviewRow]]
    children_by_review: dict[UUID, list[DraftRow]]


class RefineTarget(BaseModel):
    draft: DraftRow
    ancestors: list[DraftRow]
    check: str


class RegenerateTarget(BaseModel):
    review: ReviewRow
    draft: DraftRow


def index_ledger(drafts: list[DraftRow], reviews: list[ReviewRow]) -> LedgerIndex:
    """Indexes drafts and reviews for lookups, keeping the input order."""
    index = LedgerIndex(
        drafts=drafts,
        drafts_by_id={},
        reviews_by_id={},
        reviews_by_draft={},
        children_by_review={},
    )
    for draft in drafts:
        index.drafts_by_id[draft.draft_id] = draft
        if draft.review_id is not None:
            index.children_by_review.setdefault(draft.review_id, []).append(draft)
    for review in reviews:
        index.reviews_by_id[review.review_id] = review
        index.reviews_by_draft.setdefault(review.draft_id, []).append(review)
    return index


def ancestors_of(index: LedgerIndex, draft_id: UUID) -> list[DraftRow]:
    """Lists the drafts a draft was repaired from.

    Returns:
        The ancestors, parent first and the generated draft last.
    """
    chain: list[DraftRow] = []
    current = index.drafts_by_id[draft_id]
    while current.review_id is not None:
        current = index.drafts_by_id[index.reviews_by_id[current.review_id].draft_id]
        chain.append(current)
    return chain


def next_check(index: LedgerIndex, draft_id: UUID) -> str | None:
    """Finds the next quality check a draft owes.

    Returns:
        The first check in CHECK_ORDER the draft still owes, or None when it owes none.
    """
    reviews = index.reviews_by_draft.get(draft_id, [])
    for check in CHECK_ORDER:
        by_check = [review for review in reviews if review.reviewer == check]
        if not by_check:
            return check
        if any(review.action == ACTION_REJECT for review in by_check):
            return None
    return None


def refine_targets(index: LedgerIndex) -> list[RefineTarget]:
    """Lists the drafts that still owe a quality check, with the drafts they were repaired from."""
    targets: list[RefineTarget] = []
    for draft in index.drafts:
        if (
            draft.review_id is not None
            and index.reviews_by_id[draft.review_id].reviewer == REVIEWER_HUMAN
        ):
            continue
        check = next_check(index, draft.draft_id)
        if check is None:
            continue
        targets.append(
            RefineTarget(draft=draft, ancestors=ancestors_of(index, draft.draft_id), check=check)
        )
    return targets


def regenerate_requests(index: LedgerIndex) -> list[ReviewRow]:
    """Lists every human rewrite and reanswer request, served or not."""
    return [
        review
        for review in index.reviews_by_id.values()
        if review.reviewer == REVIEWER_HUMAN and review.action in REGENERATING_ACTIONS
    ]


def regenerate_targets(index: LedgerIndex) -> list[RegenerateTarget]:
    """Lists the human rewrite and reanswer requests that have no child draft yet."""
    return [
        RegenerateTarget(review=review, draft=index.drafts_by_id[review.draft_id])
        for review in regenerate_requests(index)
        if review.review_id not in index.children_by_review
    ]


def is_final(reviews: list[ReviewRow]) -> bool:
    """Tells whether a draft has reviews and every one of them passes."""
    return bool(reviews) and all(review.action in PASSING_ACTIONS for review in reviews)


def final_drafts(index: LedgerIndex) -> list[DraftRow]:
    """Lists the drafts that may be promoted, in creation order.

    Note:
        A draft that still owes a quality check is not final even when its stored reviews pass,
        so a check that failed in cq-refine keeps the draft out until a rerun stores it.
    """
    owing = {target.draft.draft_id for target in refine_targets(index)}
    return [
        draft
        for draft in index.drafts
        if draft.draft_id not in owing and is_final(index.reviews_by_draft.get(draft.draft_id, []))
    ]


def dropped_reviews(index: LedgerIndex) -> list[ReviewRow]:
    """Lists check rejections that produced no child draft."""
    checks = (REVIEWER_ILL_POSED, REVIEWER_COMPOSITE_QUESTION)
    return [
        review
        for review in index.reviews_by_id.values()
        if review.reviewer in checks
        and review.action == ACTION_REJECT
        and review.review_id not in index.children_by_review
    ]

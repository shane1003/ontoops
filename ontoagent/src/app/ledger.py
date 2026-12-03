from app.config import PASSING_ACTIONS, REVIEWER_GROUNDED
from app.models import TripleDraftRow, TripleReviewRow


def check_targets(
    drafts: list[TripleDraftRow], reviews: list[TripleReviewRow]
) -> list[TripleDraftRow]:
    """Lists the drafts that have no grounded review yet, in draft order."""
    checked = {review.draft_id for review in reviews if review.reviewer == REVIEWER_GROUNDED}
    return [draft for draft in drafts if draft.draft_id not in checked]


def final_drafts(
    drafts: list[TripleDraftRow], reviews: list[TripleReviewRow]
) -> list[TripleDraftRow]:
    """Lists the drafts that have reviews and whose every review passes, in draft order."""
    reviewed = {review.draft_id for review in reviews}
    blocked = {review.draft_id for review in reviews if review.action not in PASSING_ACTIONS}
    return [
        draft for draft in drafts if draft.draft_id in reviewed and draft.draft_id not in blocked
    ]

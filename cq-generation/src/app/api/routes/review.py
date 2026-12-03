from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from app.api.deps import ServicesDep, review_submission
from app.models import ReviewsAppended, ReviewSubmission, ReviewTree
from app.stages import append_reviews, review_tree

NOT_FOUND = {"description": "No document with this id, or it has no paragraphs yet"}
router = APIRouter(prefix="/review/documents", tags=["review"])


@router.get(
    "/{document_id}",
    summary="List the drafts and reviews for human review",
    responses={404: NOT_FOUND},
)
def review_document(document_id: UUID, services: ServicesDep) -> ReviewTree:
    """Lists the document's paragraphs with their drafts and reviews for the human review step."""
    return review_tree(document_id, services)


@router.post(
    "/{document_id}/reviews",
    summary="Post human reviews on the drafts",
    responses={404: NOT_FOUND},
)
def submit_reviews(
    submission: Annotated[ReviewSubmission, Depends(review_submission)],
    services: ServicesDep,
) -> ReviewsAppended:
    """Appends human reviews (accept, rewrite, reanswer, drop) to the document's drafts.

    Every draft in the body must belong to the document; otherwise nothing is stored.
    """
    return append_reviews(submission, services)

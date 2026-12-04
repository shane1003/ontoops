import itertools
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app_factory import SECURITY_ZONE
from pydantic import BaseModel

from app.config import ACTION_ACCEPT, ACTION_REJECT, REVIEWER_GROUNDED
from app.ledger import check_targets, final_drafts
from app.models import TripleDraftRow, TripleReviewRow

HUMAN = "human"
EPOCH = datetime.fromtimestamp(0, UTC)
CLOCK = itertools.count()
PARAGRAPH_ID = uuid.uuid4()


class Mark(BaseModel):
    reviewer: str
    action: str


GROUNDED_ACCEPT = Mark(reviewer=REVIEWER_GROUNDED, action=ACTION_ACCEPT)
GROUNDED_REJECT = Mark(reviewer=REVIEWER_GROUNDED, action=ACTION_REJECT)
HUMAN_ACCEPT = Mark(reviewer=HUMAN, action=ACTION_ACCEPT)
HUMAN_REJECT = Mark(reviewer=HUMAN, action=ACTION_REJECT)
UNKNOWN_APPROVE = Mark(reviewer=HUMAN, action="approve")


def draft() -> TripleDraftRow:
    return TripleDraftRow(
        draft_id=uuid.uuid4(),
        paragraph_id=PARAGRAPH_ID,
        subject=SECURITY_ZONE.subject,
        predicate=SECURITY_ZONE.predicate,
        object=SECURITY_ZONE.object,
        annotation="",
        created_at=EPOCH + timedelta(microseconds=next(CLOCK)),
    )


def review(target: TripleDraftRow, mark: Mark) -> TripleReviewRow:
    return TripleReviewRow(
        review_id=uuid.uuid4(),
        draft_id=target.draft_id,
        reviewer=mark.reviewer,
        action=mark.action,
        feedback="",
        created_at=EPOCH + timedelta(microseconds=next(CLOCK)),
    )


def test_check_targets_list_drafts_without_a_grounded_review_in_order() -> None:
    a, b, c = draft(), draft(), draft()
    targets = check_targets([a, b, c], [review(b, GROUNDED_ACCEPT)])
    assert targets == [a, c], f"targets were {targets}"


def test_check_targets_skip_a_rejected_draft() -> None:
    a = draft()
    targets = check_targets([a], [review(a, GROUNDED_REJECT)])
    assert targets == [], f"targets were {targets}"


def test_check_targets_do_not_count_another_reviewer_as_the_check() -> None:
    a = draft()
    targets = check_targets([a], [review(a, HUMAN_ACCEPT)])
    assert targets == [a], f"targets were {targets}"


def test_final_drafts_need_at_least_one_review() -> None:
    finals = final_drafts([draft()], [])
    assert finals == [], f"finals were {finals}"


def test_final_drafts_include_an_accepted_draft() -> None:
    a = draft()
    finals = final_drafts([a], [review(a, GROUNDED_ACCEPT)])
    assert finals == [a], f"finals were {finals}"


@pytest.mark.parametrize("blocking", [GROUNDED_REJECT, HUMAN_REJECT, UNKNOWN_APPROVE])
def test_final_drafts_block_any_other_action(blocking: Mark) -> None:
    a = draft()
    finals = final_drafts([a], [review(a, GROUNDED_ACCEPT), review(a, blocking)])
    assert finals == [], f"a {blocking} review did not block: {finals}"


def test_final_drafts_keep_draft_order() -> None:
    a, b, c = draft(), draft(), draft()
    reviews = [review(b, GROUNDED_ACCEPT), review(c, GROUNDED_REJECT), review(a, GROUNDED_ACCEPT)]
    finals = final_drafts([a, b, c], reviews)
    assert finals == [a, b], f"finals were {finals}"

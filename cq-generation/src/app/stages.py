import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

import openai
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import (
    ACTION_ACCEPT,
    ACTION_NOTE,
    ACTION_REJECT,
    ACTION_REWRITE,
    CQ_CHECK_CONCURRENCY,
    CQ_GENERATE_CONCURRENCY,
    MAX_REFINE_ROUNDS,
    REVIEWER_COMPOSITE_ANSWER,
    REVIEWER_COMPOSITE_QUESTION,
    REVIEWER_ILL_POSED,
)
from app.errors import EmptyUploadError, NotFoundError, StageFailedError
from app.ledger import (
    LedgerIndex,
    RefineTarget,
    RegenerateTarget,
    final_drafts,
    index_ledger,
    is_final,
    refine_targets,
    regenerate_requests,
    regenerate_targets,
)
from app.models import (
    DocumentCreated,
    DocumentUpload,
    DraftNode,
    DraftsGenerated,
    DraftsRegenerated,
    NewDocument,
    NewDraft,
    NewReview,
    ParagraphNode,
    ParagraphRow,
    ParagraphsExtracted,
    Promoted,
    RefineSummary,
    ReviewNode,
    ReviewsAppended,
    ReviewSubmission,
    ReviewTree,
)
from app.services import Services
from app.store import Store
from cq_generator.checks import check_composite_answer, check_composite_question, check_ill_posed
from cq_generator.errors import CQGeneratorError
from cq_generator.generate import generate_cqs
from cq_generator.models import (
    CheckVerdict,
    FeedbackRequest,
    QAPair,
    RephraseRequest,
    SourceParagraph,
)
from cq_generator.regenerate import reanswer, rewrite
from cq_generator.repairs import rephrase, split
from paragraph_extract.errors import ParagraphExtractError

logger = logging.getLogger(__name__)
# What one unit's model call fails with after its retries; any other error stops the stage.
UNIT_FAILURES = (
    ModelError,
    openai.APIError,
    openai.LengthFinishReasonError,
    CQGeneratorError,
    ParagraphExtractError,
)

CHECK_FUNCTIONS: dict[str, Callable[[QAPair, BaseChatModel], CheckVerdict]] = {
    REVIEWER_ILL_POSED: check_ill_posed,
    REVIEWER_COMPOSITE_QUESTION: check_composite_question,
    REVIEWER_COMPOSITE_ANSWER: check_composite_answer,
}


class CheckOutcome(BaseModel):
    target: RefineTarget
    action: str
    reason: str
    needs_repair: bool


class RepairJob(BaseModel):
    outcome: CheckOutcome
    paragraph_text: str


class FeedbackJob(BaseModel):
    target: RegenerateTarget
    paragraph_text: str


@dataclass(frozen=True)
class FanOut:
    """One stage's fan-out: its name for the log and how many units the document has in all."""

    stage: str
    total: int


def collect[T, U](fan_out: FanOut, futures: dict[Future[T], U]) -> tuple[list[T], list[U]]:
    """Reads every unit of a fan-out, logging and leaving out the units whose model call failed.

    Args:
        fan_out: The stage name for the log and the error, and the document's unit count.
        futures: Each submitted unit's future and the id it is logged by, in submission order.

    Note:
        The ratio is taken over every unit of the document, finished ones included, so a rerun
        that only retries the failed units is judged against the same denominator.

    Returns:
        The results of the units that finished, in submission order, and the ids of those that
        failed.

    Raises:
        StageFailedError: when more than 30% of the document's units failed.
    """
    most_failed = 0.3
    results: list[T] = []
    failed: list[U] = []
    for future, unit in futures.items():
        try:
            results.append(future.result())
        except UNIT_FAILURES as error:
            logger.warning("%s: unit %s failed: %s", fan_out.stage, unit, error)
            failed.append(unit)
    if len(failed) > most_failed * fan_out.total:
        raise StageFailedError(
            f"{fan_out.stage}: {len(failed)} of {fan_out.total} units failed; see the service log"
        )
    return results, failed


def load_ledger(document_id: UUID, store: Store) -> LedgerIndex:
    """Reads the drafts and reviews of a document into a ledger index."""
    return index_ledger(store.drafts(document_id), store.reviews(document_id))


def require_paragraphs(document_id: UUID, store: Store) -> list[ParagraphRow]:
    """Returns the document's paragraphs.

    Raises:
        NotFoundError: when the document does not exist or has no paragraphs.
    """
    if not store.document_exists(document_id):
        raise NotFoundError(f"document {document_id} does not exist")
    paragraphs = store.paragraphs(document_id)
    if not paragraphs:
        raise NotFoundError(
            f"document {document_id} has no paragraphs; run paragraph-extract first"
        )
    return paragraphs


def register_document(upload: DocumentUpload, services: Services) -> DocumentCreated:
    """Stores an uploaded PDF as a new document, even when the same bytes exist already.

    Raises:
        EmptyUploadError: when the upload has no bytes.
    """
    if not upload.pdf:
        raise EmptyUploadError("uploaded PDF is empty")
    sha256 = hashlib.sha256(upload.pdf).hexdigest()
    document_id = services.store.add_document(
        NewDocument(name=upload.name, sha256=sha256, pdf=upload.pdf)
    )
    return DocumentCreated(document_id=document_id, name=upload.name, sha256=sha256)


def extract_paragraphs(document_id: UUID, services: Services) -> ParagraphsExtracted:
    """Extracts the document's paragraphs once.

    Returns:
        The stored paragraph count, the same on every call.

    Raises:
        NotFoundError: when the document does not exist.
    """
    existing = services.store.paragraphs(document_id)
    if existing:
        return ParagraphsExtracted(document_id=document_id, paragraphs=len(existing))
    pdf = services.store.document_pdf(document_id)
    if pdf is None:
        raise NotFoundError(f"document {document_id} does not exist")
    count = services.store.add_paragraphs(document_id, services.extractor(pdf))
    return ParagraphsExtracted(document_id=document_id, paragraphs=count)


def generate_one(paragraph: ParagraphRow, services: Services) -> int:
    """Generates and stores the drafts of one paragraph.

    Returns:
        The number of drafts made, possibly zero.
    """
    pairs = generate_cqs(
        SourceParagraph(heading_path=paragraph.heading_path, text=paragraph.text), services.chat
    )
    services.store.add_drafts(
        [
            NewDraft(
                paragraph_id=paragraph.paragraph_id, question=pair.question, answer=pair.answer
            )
            for pair in pairs
        ]
    )
    return len(pairs)


def generate_drafts(document_id: UUID, services: Services) -> DraftsGenerated:
    """Generates drafts for every paragraph that has none yet.

    Note:
        A failed paragraph stores nothing, so a rerun generates for it again.
    """
    paragraphs = require_paragraphs(document_id, services.store)
    index = load_ledger(document_id, services.store)
    generated = {draft.paragraph_id for draft in index.drafts if draft.review_id is None}
    targets = [item for item in paragraphs if item.paragraph_id not in generated]
    with ThreadPoolExecutor(max_workers=CQ_GENERATE_CONCURRENCY) as pool:
        futures = {pool.submit(generate_one, item, services): item.paragraph_id for item in targets}
    counts, failed = collect(FanOut("cq-generate", len(paragraphs)), futures)
    return DraftsGenerated(
        document_id=document_id, paragraphs=len(targets), drafts=sum(counts), failed=len(failed)
    )


def check_one(target: RefineTarget, services: Services) -> CheckOutcome:
    """Runs one quality check on a draft.

    Returns:
        The outcome; its review is already stored unless needs_repair is set.
    """
    pair = QAPair(question=target.draft.question, answer=target.draft.answer)
    verdict = CHECK_FUNCTIONS[target.check](pair, services.chat)
    review = NewReview(draft_id=target.draft.draft_id, reviewer=target.check, action=ACTION_ACCEPT)
    if not verdict.defective:
        services.store.record_review(review, [])
        return CheckOutcome(target=target, action=ACTION_ACCEPT, reason="", needs_repair=False)
    if target.check == REVIEWER_COMPOSITE_ANSWER:
        action = ACTION_NOTE
    elif len(target.ancestors) >= MAX_REFINE_ROUNDS:
        action = ACTION_REJECT
    else:
        return CheckOutcome(
            target=target, action=ACTION_REJECT, reason=verdict.reason or "", needs_repair=True
        )
    final = review.model_copy(update={"action": action, "feedback": verdict.reason or ""})
    services.store.record_review(final, [])
    return CheckOutcome(
        target=target, action=action, reason=verdict.reason or "", needs_repair=False
    )


def repair_one(job: RepairJob, services: Services) -> int:
    """Repairs a rejected draft and writes the rejection with its children in one transaction.

    Returns:
        The number of children stored, zero when none differs from the draft or its ancestors.
    """
    target = job.outcome.target
    pair = QAPair(question=target.draft.question, answer=target.draft.answer)
    if target.check == REVIEWER_ILL_POSED:
        request = RephraseRequest(
            pair=pair, reason=job.outcome.reason, paragraph_text=job.paragraph_text
        )
        fixed = rephrase(request, services.chat)
        children = [fixed] if fixed is not None else []
    else:
        children = split(pair, services.chat)
    # A child equal to the draft or an ancestor is unrepaired and would be re-checked to the limit.
    seen = {(d.question, d.answer) for d in (target.draft, *target.ancestors)}
    children = [c for c in children if (c.question, c.answer) not in seen]
    rejection = NewReview(
        draft_id=target.draft.draft_id,
        reviewer=target.check,
        action=ACTION_REJECT,
        feedback=job.outcome.reason,
    )
    services.store.record_review(rejection, children)
    return len(children)


def refine_drafts(document_id: UUID, services: Services) -> RefineSummary:
    """Checks and repairs drafts in waves until no draft owes a check.

    Note:
        A draft whose check or repair failed stores nothing and is left out of the later waves of
        this request, so the loop ends; a rerun checks it again. Each wave's checks and repairs
        are one fan-out each for the failure limit.
    """
    paragraphs = require_paragraphs(document_id, services.store)
    texts = {item.paragraph_id: item.text for item in paragraphs}
    waves = checks = accepted = rejected = noted = children = dropped = 0
    failed: set[UUID] = set()
    index = load_ledger(document_id, services.store)
    targets = refine_targets(index)
    # A rerun only checks the drafts that still owe one, so the ratio is over every draft.
    checking_all = FanOut("cq-refine check", len(index.drafts))
    repairing_all = FanOut("cq-refine repair", len(index.drafts))
    while targets:
        waves += 1
        with ThreadPoolExecutor(max_workers=CQ_CHECK_CONCURRENCY) as pool:
            checking = {pool.submit(check_one, t, services): t.draft.draft_id for t in targets}
        outcomes, failed_checks = collect(checking_all, checking)
        jobs = [
            RepairJob(outcome=outcome, paragraph_text=texts[outcome.target.draft.paragraph_id])
            for outcome in outcomes
            if outcome.needs_repair
        ]
        with ThreadPoolExecutor(max_workers=CQ_GENERATE_CONCURRENCY) as pool:
            repairing = {
                pool.submit(repair_one, job, services): job.outcome.target.draft.draft_id
                for job in jobs
            }
        child_counts, failed_repairs = collect(repairing_all, repairing)
        failed.update(failed_checks, failed_repairs)
        checks += len(outcomes)
        accepted += sum(outcome.action == ACTION_ACCEPT for outcome in outcomes)
        rejected += sum(outcome.action == ACTION_REJECT for outcome in outcomes)
        noted += sum(outcome.action == ACTION_NOTE for outcome in outcomes)
        children += sum(child_counts)
        dropped += sum(
            outcome.action == ACTION_REJECT and not outcome.needs_repair for outcome in outcomes
        ) + sum(count == 0 for count in child_counts)
        targets = [
            target
            for target in refine_targets(load_ledger(document_id, services.store))
            if target.draft.draft_id not in failed
        ]
    return RefineSummary(
        document_id=document_id,
        waves=waves,
        checks=checks,
        accepted=accepted,
        rejected=rejected,
        noted=noted,
        children=children,
        dropped=dropped,
        failed=len(failed),
    )


def regenerate_one(job: FeedbackJob, services: Services) -> int:
    """Writes the child draft a human rewrite or reanswer request asked for.

    Returns:
        Always 1, the number of drafts written.
    """
    draft = job.target.draft
    review = job.target.review
    request = FeedbackRequest(
        pair=QAPair(question=draft.question, answer=draft.answer),
        feedback=review.feedback,
        paragraph_text=job.paragraph_text,
    )
    if review.action == ACTION_REWRITE:
        pair = rewrite(request, services.chat)
    else:
        pair = reanswer(request, services.chat)
    services.store.add_drafts(
        [
            NewDraft(
                paragraph_id=draft.paragraph_id,
                question=pair.question,
                answer=pair.answer,
                review_id=review.review_id,
            )
        ]
    )
    return 1


def regenerate_drafts(document_id: UUID, services: Services) -> DraftsRegenerated:
    """Creates a child draft for every human rewrite or reanswer request without one.

    Note:
        A failed request stores no child, so a rerun serves it again.
    """
    paragraphs = require_paragraphs(document_id, services.store)
    texts = {item.paragraph_id: item.text for item in paragraphs}
    index = load_ledger(document_id, services.store)
    targets = regenerate_targets(index)
    jobs = [
        FeedbackJob(target=target, paragraph_text=texts[target.draft.paragraph_id])
        for target in targets
    ]
    with ThreadPoolExecutor(max_workers=CQ_GENERATE_CONCURRENCY) as pool:
        futures = {
            pool.submit(regenerate_one, job, services): job.target.review.review_id for job in jobs
        }
    counts, failed = collect(FanOut("cq-regenerate", len(regenerate_requests(index))), futures)
    return DraftsRegenerated(document_id=document_id, regenerated=sum(counts), failed=len(failed))


def promote_drafts(document_id: UUID, services: Services) -> Promoted:
    """Copies the final drafts to the product table.

    Returns:
        Every product of the document, not only those this call added.
    """
    require_paragraphs(document_id, services.store)
    services.store.add_products(final_drafts(load_ledger(document_id, services.store)))
    products = services.store.products(document_id)
    return Promoted(document_id=document_id, cq_ids=[product.cq_id for product in products])


def review_tree(document_id: UUID, services: Services) -> ReviewTree:
    """Lists paragraphs with their drafts and reviews for the human review step."""
    paragraphs = require_paragraphs(document_id, services.store)
    index = load_ledger(document_id, services.store)
    drafts_by_paragraph: dict[UUID, list[DraftNode]] = {}
    for draft in index.drafts:
        reviews = index.reviews_by_draft.get(draft.draft_id, [])
        drafts_by_paragraph.setdefault(draft.paragraph_id, []).append(
            DraftNode(
                draft_id=draft.draft_id,
                question=draft.question,
                answer=draft.answer,
                review_id=draft.review_id,
                created_at=draft.created_at,
                final=is_final(reviews),
                reviews=[
                    ReviewNode(
                        review_id=review.review_id,
                        reviewer=review.reviewer,
                        action=review.action,
                        feedback=review.feedback,
                        created_at=review.created_at,
                    )
                    for review in reviews
                ],
            )
        )
    return ReviewTree(
        document_id=document_id,
        paragraphs=[
            ParagraphNode(
                paragraph_id=item.paragraph_id,
                seq=item.seq,
                heading_path=item.heading_path,
                pages=item.pages,
                text=item.text,
                drafts=drafts_by_paragraph.get(item.paragraph_id, []),
            )
            for item in paragraphs
        ],
    )


def append_reviews(submission: ReviewSubmission, services: Services) -> ReviewsAppended:
    """Appends human reviews after checking every draft belongs to the document.

    Raises:
        NotFoundError: when the document does not exist or a review names a draft outside it.
    """
    document_id = submission.document_id
    if not services.store.document_exists(document_id):
        raise NotFoundError(f"document {document_id} does not exist")
    known = {draft.draft_id for draft in services.store.drafts(document_id)}
    for review in submission.reviews:
        if review.draft_id not in known:
            raise NotFoundError(f"draft {review.draft_id} is not in document {document_id}")
    return ReviewsAppended(review_ids=services.store.add_reviews(submission.reviews))

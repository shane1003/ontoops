import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

import openai
from langchain_core.exceptions import ModelError
from pydantic import BaseModel

from app.config import (
    ACTION_ACCEPT,
    ACTION_REJECT,
    REVIEWER_GROUNDED,
    TRIPLE_CHECK_CONCURRENCY,
    TRIPLE_MAP_CONCURRENCY,
)
from app.errors import NotFoundError, StageFailedError
from app.ledger import check_targets, final_drafts
from app.models import (
    NewTripleReview,
    ParagraphRow,
    TripleDraftRow,
    TriplesGenerated,
    TriplesPromoted,
    TriplesReviewed,
)
from app.services import Services
from app.store import Store
from conceptualizer.errors import ConceptualizerError
from terminologizer.errors import TerminologizerError
from terminologizer.grounding import check_grounded
from terminologizer.mapping import map_triples
from terminologizer.models import GroundingRequest, SourceParagraph, Triple

logger = logging.getLogger(__name__)
# What one unit's model call fails with after its retries; any other error stops the stage.
UNIT_FAILURES = (
    ModelError,
    openai.APIError,
    openai.LengthFinishReasonError,
    TerminologizerError,
    ConceptualizerError,
)


class CheckJob(BaseModel):
    paragraph: ParagraphRow
    draft: TripleDraftRow


def require_paragraphs(document_id: UUID, store: Store) -> list[ParagraphRow]:
    """Returns the document's paragraphs.

    Raises:
        NotFoundError: when the document has no paragraphs.
    """
    paragraphs = store.paragraphs(document_id)
    if not paragraphs:
        raise NotFoundError(
            f"document {document_id} has no paragraphs; run paragraph-extract first"
        )
    return paragraphs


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


def map_one(paragraph: ParagraphRow, services: Services) -> int:
    """Maps one paragraph and stores its drafts and unmapped spans.

    Returns:
        The number of triples stored.
    """
    mapped = map_triples(
        SourceParagraph(heading_path=paragraph.heading_path, text=paragraph.text), services.chat
    )
    services.store.add_drafts(paragraph.paragraph_id, mapped)
    return len(mapped.triples)


def map_document(document_id: UUID, services: Services) -> TriplesGenerated:
    """Maps every paragraph of the document that has no draft rows yet.

    Note:
        Every paragraph is submitted rather than passed to Executor.map, which cancels pending calls
        on the first error, so every call finishes and stays stored. A failed paragraph stores
        nothing, so a rerun maps it again.
    """
    paragraphs = require_paragraphs(document_id, services.store)
    mapped = services.store.mapped_paragraph_ids(document_id)
    targets = [item for item in paragraphs if item.paragraph_id not in mapped]
    with ThreadPoolExecutor(max_workers=TRIPLE_MAP_CONCURRENCY) as pool:
        futures = {pool.submit(map_one, item, services): item.paragraph_id for item in targets}
    counts, failed = collect(FanOut("triple-map", len(paragraphs)), futures)
    return TriplesGenerated(
        document_id=document_id,
        paragraphs=len(targets),
        triples=sum(counts),
        failed=len(failed),
    )


def check_one(job: CheckJob, services: Services) -> str:
    """Runs the grounded check on one draft and stores its review.

    Returns:
        The stored action, ACTION_ACCEPT or ACTION_REJECT.
    """
    request = GroundingRequest(
        paragraph=SourceParagraph(heading_path=job.paragraph.heading_path, text=job.paragraph.text),
        # A stored draft is not a model answer, so rows mapped before the blank check still load.
        triple=Triple.model_construct(
            subject=job.draft.subject, predicate=job.draft.predicate, object=job.draft.object
        ),
    )
    verdict = check_grounded(request, services.chat)
    action = ACTION_ACCEPT if verdict.grounded else ACTION_REJECT
    services.store.add_review(
        NewTripleReview(
            draft_id=job.draft.draft_id,
            reviewer=REVIEWER_GROUNDED,
            action=action,
            feedback=verdict.reason,
        )
    )
    return action


def review_document(document_id: UUID, services: Services) -> TriplesReviewed:
    """Runs the grounded check on every draft of the document that has not had it.

    Note:
        Every check is submitted before any result is read, so one failed call leaves the other
        reviews stored. A failed draft has no review, so it is not promoted and a rerun checks it.
    """
    paragraphs = require_paragraphs(document_id, services.store)
    paragraphs_by_id = {item.paragraph_id: item for item in paragraphs}
    all_drafts = services.store.drafts(document_id)
    drafts = check_targets(all_drafts, services.store.reviews(document_id))
    jobs = [
        CheckJob(paragraph=paragraphs_by_id[draft.paragraph_id], draft=draft) for draft in drafts
    ]
    with ThreadPoolExecutor(max_workers=TRIPLE_CHECK_CONCURRENCY) as pool:
        futures = {pool.submit(check_one, job, services): job.draft.draft_id for job in jobs}
    actions, failed = collect(FanOut("triple-review", len(all_drafts)), futures)
    return TriplesReviewed(
        document_id=document_id,
        accepted=actions.count(ACTION_ACCEPT),
        rejected=actions.count(ACTION_REJECT),
        failed=len(failed),
    )


def promote_document(document_id: UUID, services: Services) -> TriplesPromoted:
    """Copies the drafts whose every review passed to the product table.

    Returns:
        The document's product count, not only the products this call added.
    """
    require_paragraphs(document_id, services.store)
    store = services.store
    store.add_products(final_drafts(store.drafts(document_id), store.reviews(document_id)))
    return TriplesPromoted(document_id=document_id, triples=len(store.products(document_id)))

from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.api.deps import ServicesDep
from app.concept_stage import (
    classify_document,
    cluster_document,
    kind_document,
    lexicon_document,
    prefer_document,
    structure_document,
    support_document,
    verify_document,
)
from app.models import (
    ClustersClassified,
    DocumentRequest,
    KindsLabeled,
    LexiconBuilt,
    NamesChosen,
    StructureBuilt,
    SupportJudged,
    TboxDrafted,
    TboxPromoted,
    TboxRequest,
    TboxVerified,
    TriplesGenerated,
    TriplesPromoted,
    TriplesReviewed,
    WordsClustered,
)
from app.stage import map_document, promote_document, review_document
from app.tbox_stage import (
    draft_tbox_document,
    promote_tbox_document,
    render_document,
    verify_tbox_document,
)
from tboxcraft.models import TboxGraphs

NOT_FOUND = {"description": "No document with this id, or it has no paragraphs yet"}
STAGE_ORDER = {"description": "An earlier stage of this document has not finished"}
# Every stage keeps what it stored before a failed model call, so a rerun resumes.
MODEL_ERRORS: dict[int | str, dict[str, Any]] = {
    502: {"description": "Too many model calls failed, or an answer did not parse"},
    503: {"description": "The model endpoint failed or could not be reached"},
    504: {"description": "The model endpoint did not answer in time"},
}
router = APIRouter(prefix="/indexing", tags=["indexing"])


@router.post(
    "/triple-map",
    summary="Map every paragraph to draft triples",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def triple_map_stage(body: DocumentRequest, services: ServicesDep) -> TriplesGenerated:
    """Asks the model, one call per paragraph, for the triples the paragraph states.

    Stores one draft per triple and the spans it could not map. A rerun maps only the paragraphs
    that still have no draft, so a failed call is resumed, not repeated.
    """
    return map_document(body.document_id, services)


@router.post(
    "/triple-review",
    summary="Check every draft triple against its paragraph",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def triple_review_stage(body: DocumentRequest, services: ServicesDep) -> TriplesReviewed:
    """Runs the grounded check on every draft triple that has not had one.

    Stores one review per draft with the verdict and feedback. A rerun checks only the drafts
    without a review.
    """
    return review_document(body.document_id, services)


@router.post(
    "/triple-promote",
    summary="Promote the accepted draft triples",
    responses={404: NOT_FOUND},
)
def triple_promote_stage(body: DocumentRequest, services: ServicesDep) -> TriplesPromoted:
    """Copies the drafts whose every review passed to the product table.

    Stores one product triple per accepted draft; drafts already promoted are skipped, so a rerun
    adds nothing.
    """
    return promote_document(body.document_id, services)


@router.post(
    "/concept-support",
    summary="Judge which product triples support which CQs",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def concept_support_stage(body: DocumentRequest, services: ServicesDep) -> SupportJudged:
    """Judges each CQ with three model calls over its paragraph's product triples.

    The model chooses the triples needed to answer the question without seeing its answer,
    answers it from the chosen triples alone citing the ones it used, and the answer is graded
    against the CQ's answer. Stores one source-round selection per CQ; when the answer is correct,
    the chosen triples it cited support the CQ. A rerun judges only the CQs without a stored row.
    """
    return support_document(body.document_id, services)


@router.post(
    "/concept-lexicon",
    summary="List the words of each paragraph and build the lexicon",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_lexicon_stage(body: DocumentRequest, services: ServicesDep) -> LexiconBuilt:
    """Lists each paragraph's words with the model, then builds the document lexicon once.

    Stores the words per paragraph (text, kind, head), the lexicon entries with spellings merged by
    key, and the alignment of each supported triple's subject and object to an entry. A rerun lists
    only the paragraphs without words and builds the lexicon only when none exists.
    """
    return lexicon_document(body.document_id, services)


@router.post(
    "/concept-cluster",
    summary="Define the predicates and cluster the words",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_cluster_stage(body: DocumentRequest, services: ServicesDep) -> WordsClustered:
    """Defines the predicates with the model, then clusters the words and predicates once.

    Stores one definition per triple, the term and predicate clusters with their members, and the
    gray pairs near the threshold. A rerun defines only the triples without a definition and
    clusters only when no cluster exists.
    """
    return cluster_document(body.document_id, services)


@router.post(
    "/concept-prefer",
    summary="Name the clusters and merge the triples",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_prefer_stage(body: DocumentRequest, services: ServicesDep) -> NamesChosen:
    """Names each cluster with the model, then merges equal triples into concept triples.

    Stores pref, alter and hidden names per cluster, and one concept triple per distinct (subject,
    predicate, object) with its source triples. A rerun names only the clusters without a name and
    merges only when no concept triple exists.
    """
    return prefer_document(body.document_id, services)


@router.post(
    "/concept-verify",
    summary="Judge support again with the concept triples",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_verify_stage(body: DocumentRequest, services: ServicesDep) -> SupportJudged:
    """Judges each CQ again the same way over the concept triples.

    Stores one concept-round selection per CQ. A rerun judges only the CQs without a stored row.
    """
    return verify_document(body.document_id, services)


@router.post(
    "/concept-structure",
    summary="Build the term nodes and their relations",
    responses={404: NOT_FOUND, 409: STAGE_ORDER},
)
def concept_structure_stage(body: DocumentRequest, services: ServicesDep) -> StructureBuilt:
    """Groups the terms by the CQs their concept triples support and relates the groups.

    Stores one node per set of terms with the same supporting CQs, and the contains, shares and
    kind_of relations between nodes. A rerun writes nothing when nodes exist.
    """
    return structure_document(body.document_id, services)


@router.post(
    "/concept-kind",
    summary="Label the kind of knowledge each supported triple states",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_kind_stage(body: DocumentRequest, services: ServicesDep) -> KindsLabeled:
    """Asks the model, one call per paragraph, which kind of knowledge each triple states.

    Stores one kind per triple. A rerun labels only the paragraphs that still have an unlabeled
    triple.
    """
    return kind_document(body.document_id, services)


@router.post(
    "/concept-classify",
    summary="Decide class, individual or value for each term cluster",
    responses={404: NOT_FOUND, 409: STAGE_ORDER, **MODEL_ERRORS},
)
def concept_classify_stage(body: DocumentRequest, services: ServicesDep) -> ClustersClassified:
    """Decides class, individual or value per term cluster, asking the model on conflicts.

    Stores one kind per cluster with the rule or model that decided it. A rerun decides only the
    clusters without a kind.
    """
    return classify_document(body.document_id, services)


@router.post(
    "/tbox-draft",
    summary="Draft the TBox and ABox from the classified clusters",
    responses={404: NOT_FOUND, 409: STAGE_ORDER},
)
def tbox_draft_stage(body: DocumentRequest, services: ServicesDep) -> TboxDrafted:
    """Turns the classified clusters and the concept triples into a TBox and ABox draft.

    Stores the draft rows with their source triples. Concept triples whose subject is a value give
    no edge and are counted. A rerun writes nothing when a draft exists and reports the same
    counts.
    """
    return draft_tbox_document(body.document_id, services)


@router.post(
    "/tbox-verify",
    summary="Verify the draft as Turtle",
    responses={404: NOT_FOUND, 409: STAGE_ORDER},
)
def tbox_verify_stage(body: DocumentRequest, services: ServicesDep) -> TboxVerified:
    """Renders the draft as Turtle and checks syntax, punning, HermiT consistency and OOPS!.

    Stores one verification per call with the verdicts and the report. Syntax, punning and an
    inconsistent ontology fail it; OOPS! is advisory; a missing HermiT or OOPS! endpoint is
    recorded as skipped.
    """
    return verify_tbox_document(body.document_id, services)


@router.post(
    "/tbox-promote",
    summary="Promote the verified draft as a snapshot",
    responses={404: NOT_FOUND, 409: STAGE_ORDER},
)
def tbox_promote_stage(body: TboxRequest, services: ServicesDep) -> TboxPromoted:
    """Copies the draft to the production tables under a new snapshot with its Turtle.

    Stores the snapshot with the tbox, abox, prov and derived Turtle rendered under the requested
    base IRI.
    Every call makes a new snapshot.
    """
    return promote_tbox_document(body, services)


@router.get(
    "/tbox-ttl",
    summary="Render the draft as Turtle",
    responses={404: NOT_FOUND, 409: STAGE_ORDER},
)
def tbox_ttl(query: Annotated[TboxRequest, Query()], services: ServicesDep) -> TboxGraphs:
    """Renders the draft as tbox, abox, prov and derived Turtle under the requested base IRI.

    Writes nothing.
    """
    return render_document(query, services.store)

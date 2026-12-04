from typing import Annotated, Any

from fastapi import APIRouter, Depends

from app.api.deps import ServicesDep, read_upload
from app.models import (
    DocumentCreated,
    DocumentRequest,
    DocumentUpload,
    DraftsGenerated,
    DraftsRegenerated,
    ParagraphsExtracted,
    Promoted,
    RefineSummary,
)
from app.stages import (
    extract_paragraphs,
    generate_drafts,
    promote_drafts,
    refine_drafts,
    regenerate_drafts,
    register_document,
)

NOT_FOUND = {"description": "No document with this id, or it has no paragraphs yet"}
# Every stage keeps what it stored before a failed model call, so a rerun resumes.
MODEL_ERRORS: dict[int | str, dict[str, Any]] = {
    502: {"description": "Too many model calls failed, an answer did not parse, or ODL failed"},
    503: {"description": "The model endpoint failed or could not be reached"},
    504: {"description": "The model endpoint did not answer in time"},
}
EMPTY_UPLOAD = {"description": "The upload is empty or its PDF has no text blocks"}
router = APIRouter(prefix="/indexing", tags=["indexing"])


@router.post(
    "/documents",
    summary="Register an uploaded PDF as a document",
    responses={422: EMPTY_UPLOAD},
)
def upload_document(
    upload: Annotated[DocumentUpload, Depends(read_upload)],
    services: ServicesDep,
) -> DocumentCreated:
    """Stores the uploaded PDF as a new document with its sha256.

    The same bytes uploaded again make another document; a rerun of the pipeline starts here.
    """
    return register_document(upload, services)


@router.post(
    "/paragraph-extract",
    summary="Extract the document's paragraphs",
    responses={404: NOT_FOUND, 422: EMPTY_UPLOAD, **MODEL_ERRORS},
)
def paragraph_extract_stage(body: DocumentRequest, services: ServicesDep) -> ParagraphsExtracted:
    """Converts the PDF through the ODL service and extracts the paragraphs with the model once.

    Stores one row per paragraph with its heading path, pages and text. A rerun writes nothing when
    paragraphs exist.
    """
    return extract_paragraphs(body.document_id, services)


@router.post(
    "/cq-generate",
    summary="Generate draft CQs for each paragraph",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def cq_generate_stage(body: DocumentRequest, services: ServicesDep) -> DraftsGenerated:
    """Asks the model, one call per paragraph, for competency questions with their answers.

    Stores the question and answer drafts per paragraph. A rerun generates only for the paragraphs
    without drafts.
    """
    return generate_drafts(body.document_id, services)


@router.post(
    "/cq-refine",
    summary="Check and repair the drafts",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def cq_refine_stage(body: DocumentRequest, services: ServicesDep) -> RefineSummary:
    """Checks every draft that owes a check and repairs the failing ones, wave by wave.

    Stores one review per check and child drafts for the repairs. A rerun continues from the drafts
    still owing a check.
    """
    return refine_drafts(body.document_id, services)


@router.post(
    "/cq-regenerate",
    summary="Regenerate the drafts the reviewers asked to change",
    responses={404: NOT_FOUND, **MODEL_ERRORS},
)
def cq_regenerate_stage(body: DocumentRequest, services: ServicesDep) -> DraftsRegenerated:
    """Creates a child draft for every human rewrite or reanswer request that has none.

    Stores the regenerated drafts. A rerun serves only the requests still without a child.
    """
    return regenerate_drafts(body.document_id, services)


@router.post(
    "/cq-promote",
    summary="Promote the final drafts to product CQs",
    responses={404: NOT_FOUND},
)
def cq_promote_stage(body: DocumentRequest, services: ServicesDep) -> Promoted:
    """Copies the final drafts to the product table.

    Stores one product CQ per accepted final draft; drafts already promoted are skipped, so a rerun
    adds nothing.
    """
    return promote_drafts(body.document_id, services)

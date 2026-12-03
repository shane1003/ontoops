from typing import Annotated
from uuid import UUID

from fastapi import Depends, Form, Request, UploadFile

from app.models import DocumentUpload, NewReview, ReviewSubmission
from app.services import Services

DEFAULT_UPLOAD_NAME = "document.pdf"


def read_upload(file: UploadFile, name: Annotated[str | None, Form()] = None) -> DocumentUpload:
    """Reads the posted PDF; the name falls back to the file name."""
    return DocumentUpload(name=name or file.filename or DEFAULT_UPLOAD_NAME, pdf=file.file.read())


def review_submission(document_id: UUID, body: list[NewReview]) -> ReviewSubmission:
    """Joins the document id in the path with the posted reviews."""
    return ReviewSubmission(document_id=document_id, reviews=body)


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]

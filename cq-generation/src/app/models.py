from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class NewDocument(BaseModel):
    name: str
    sha256: str
    pdf: bytes


class DocumentUpload(BaseModel):
    name: str
    pdf: bytes


class ParagraphRow(BaseModel):
    paragraph_id: UUID
    document_id: UUID
    seq: int
    heading_path: list[str]
    pages: list[int]
    text: str


class DraftRow(BaseModel):
    draft_id: UUID
    paragraph_id: UUID
    question: str
    answer: str
    review_id: UUID | None
    created_at: datetime


class ReviewRow(BaseModel):
    review_id: UUID
    draft_id: UUID
    reviewer: str
    action: str
    feedback: str
    created_at: datetime


class ProductRow(BaseModel):
    cq_id: UUID
    paragraph_id: UUID
    question: str
    answer: str


class NewDraft(BaseModel):
    paragraph_id: UUID
    question: str
    answer: str
    review_id: UUID | None = None


class NewReview(BaseModel):
    draft_id: UUID
    reviewer: str = Field(min_length=1)
    action: str = Field(min_length=1)
    feedback: str = ""


class DocumentRequest(BaseModel):
    document_id: UUID


class DocumentCreated(BaseModel):
    document_id: UUID
    name: str
    sha256: str


class ParagraphsExtracted(BaseModel):
    document_id: UUID
    # Paragraphs the document holds, not only those created by this call.
    paragraphs: int


class DraftsGenerated(BaseModel):
    document_id: UUID
    paragraphs: int
    drafts: int
    # Model calls of this request that failed after their retries.
    failed: int


class RefineSummary(BaseModel):
    document_id: UUID
    waves: int
    checks: int
    accepted: int
    rejected: int
    noted: int
    children: int
    dropped: int
    # Model calls of this request that failed after their retries.
    failed: int


class DraftsRegenerated(BaseModel):
    document_id: UUID
    regenerated: int
    # Model calls of this request that failed after their retries.
    failed: int


class Promoted(BaseModel):
    document_id: UUID
    cq_ids: list[UUID]


class ReviewNode(BaseModel):
    review_id: UUID
    reviewer: str
    action: str
    feedback: str
    created_at: datetime


class DraftNode(BaseModel):
    draft_id: UUID
    question: str
    answer: str
    review_id: UUID | None
    created_at: datetime
    final: bool
    reviews: list[ReviewNode]


class ParagraphNode(BaseModel):
    paragraph_id: UUID
    seq: int
    heading_path: list[str]
    pages: list[int]
    text: str
    drafts: list[DraftNode]


class ReviewTree(BaseModel):
    document_id: UUID
    paragraphs: list[ParagraphNode]


class ReviewSubmission(BaseModel):
    document_id: UUID
    reviews: list[NewReview]


class ReviewsAppended(BaseModel):
    review_ids: list[UUID]

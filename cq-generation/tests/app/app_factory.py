import hashlib
from uuid import UUID

from langchain_core.language_models import BaseChatModel

from app.models import DraftRow, NewDocument, NewDraft
from app.services import Services
from app.store import Store
from paragraph_extract import Paragraph

SAMPLE_PDF = b"%PDF-1.7 sample"
SAMPLE_QUESTION = "What is the firing range of the K9 howitzer?"
SAMPLE_ANSWER = "40 km"


def paragraphs_of(texts: tuple[str, ...]) -> list[Paragraph]:
    """Paragraphs numbered from zero under the heading "Chapter 1", on page 1."""
    return [
        Paragraph(seq=index, heading_path=["Chapter 1"], pages=[1], text=text)
        for index, text in enumerate(texts)
    ]


def document_with(store: Store, texts: tuple[str, ...]) -> UUID:
    """Adds a document named "sample.pdf" with SAMPLE_PDF and the given paragraphs."""
    document_id = store.add_document(
        NewDocument(
            name="sample.pdf", sha256=hashlib.sha256(SAMPLE_PDF).hexdigest(), pdf=SAMPLE_PDF
        )
    )
    store.add_paragraphs(document_id, paragraphs_of(texts))
    return document_id


def draft_on(store: Store, document_id: UUID) -> DraftRow:
    """Adds one generated draft on the first paragraph of the document."""
    first = store.paragraphs(document_id)[0]
    (draft_id,) = store.add_drafts(
        [
            NewDraft(
                paragraph_id=first.paragraph_id,
                question=SAMPLE_QUESTION,
                answer=SAMPLE_ANSWER,
            )
        ]
    )
    return next(draft for draft in store.drafts(document_id) if draft.draft_id == draft_id)


class RecordingExtractor:
    """Stands in for the paragraph extractor: records each PDF and returns one paragraph."""

    def __init__(self) -> None:
        self.calls: list[bytes] = []

    def __call__(self, pdf: bytes) -> list[Paragraph]:
        self.calls.append(pdf)
        return paragraphs_of(("Extracted paragraph.",))


def services_with(store: Store, chat: BaseChatModel) -> Services:
    """Services over the store and chat with a recording extractor."""
    return Services(store=store, chat=chat, extractor=RecordingExtractor())

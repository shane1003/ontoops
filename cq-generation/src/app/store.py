from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cached_property
from uuid import UUID

import psycopg
from psycopg.rows import class_row
from psycopg_pool import ConnectionPool

from app.config import DB_CONNECT_TIMEOUT_SECONDS, DB_POOL_MAX_SIZE
from app.models import (
    DraftRow,
    NewDocument,
    NewDraft,
    NewReview,
    ParagraphRow,
    ProductRow,
    ReviewRow,
)
from cq_generator.models import QAPair
from paragraph_extract import Paragraph

INSERT_DRAFT = (
    "INSERT INTO cq_draft (paragraph_id, question, answer, review_id) "
    "VALUES (%s, %s, %s, %s) RETURNING draft_id"
)
INSERT_REVIEW = (
    "INSERT INTO cq_review (draft_id, reviewer, action, feedback) "
    "VALUES (%s, %s, %s, %s) RETURNING review_id"
)


@dataclass(frozen=True)
class Store:
    """PostgreSQL access; every method borrows a pooled connection and runs one transaction."""

    conninfo: str

    @cached_property
    def pool(self) -> ConnectionPool:
        # Opened on first use, so a Store that never touches the DB never connects.
        return ConnectionPool(
            self.conninfo,
            max_size=DB_POOL_MAX_SIZE,
            open=True,
            kwargs={"connect_timeout": DB_CONNECT_TIMEOUT_SECONDS},
        )

    def connection(self) -> AbstractContextManager[psycopg.Connection]:
        return self.pool.connection()

    def add_document(self, document: NewDocument) -> UUID:
        with self.connection() as conn:
            rows = conn.execute(
                "INSERT INTO document (name, sha256, pdf) VALUES (%s, %s, %s) "
                "RETURNING document_id",
                (document.name, document.sha256, document.pdf),
            ).fetchall()
        return rows[0][0]

    def document_exists(self, document_id: UUID) -> bool:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM document WHERE document_id = %s", (document_id,)
            ).fetchone()
        return row is not None

    def document_pdf(self, document_id: UUID) -> bytes | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT pdf FROM document WHERE document_id = %s", (document_id,)
            ).fetchone()
        return None if row is None else bytes(row[0])

    def add_paragraphs(self, document_id: UUID, paragraphs: list[Paragraph]) -> int:
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO paragraph (document_id, seq, heading_path, pages, text) "
                "VALUES (%s, %s, %s::text[], %s::int[], %s)",
                [
                    (document_id, item.seq, item.heading_path, item.pages, item.text)
                    for item in paragraphs
                ],
            )
        return len(paragraphs)

    def paragraphs(self, document_id: UUID) -> list[ParagraphRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(ParagraphRow)) as cursor:
            cursor.execute(
                "SELECT paragraph_id, document_id, seq, heading_path, pages, text "
                "FROM paragraph WHERE document_id = %s ORDER BY seq",
                (document_id,),
            )
            return cursor.fetchall()

    def add_drafts(self, drafts: list[NewDraft]) -> list[UUID]:
        if not drafts:
            return []
        draft_ids: list[UUID] = []
        with self.connection() as conn:
            for draft in drafts:
                rows = conn.execute(
                    INSERT_DRAFT,
                    (draft.paragraph_id, draft.question, draft.answer, draft.review_id),
                ).fetchall()
                draft_ids.append(rows[0][0])
        return draft_ids

    def drafts(self, document_id: UUID) -> list[DraftRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(DraftRow)) as cursor:
            cursor.execute(
                "SELECT d.* FROM cq_draft d JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY d.created_at, d.draft_id",
                (document_id,),
            )
            return cursor.fetchall()

    def reviews(self, document_id: UUID) -> list[ReviewRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(ReviewRow)) as cursor:
            cursor.execute(
                "SELECT r.* FROM cq_review r JOIN cq_draft d USING (draft_id) "
                "JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY r.created_at, r.review_id",
                (document_id,),
            )
            return cursor.fetchall()

    def record_review(self, review: NewReview, children: list[QAPair]) -> UUID:
        with self.connection() as conn:
            rows = conn.execute(
                INSERT_REVIEW,
                (review.draft_id, review.reviewer, review.action, review.feedback),
            ).fetchall()
            review_id: UUID = rows[0][0]
            for child in children:
                conn.execute(
                    "INSERT INTO cq_draft (paragraph_id, question, answer, review_id) "
                    "SELECT paragraph_id, %s::text, %s::text, %s::uuid "
                    "FROM cq_draft WHERE draft_id = %s",
                    (child.question, child.answer, review_id, review.draft_id),
                )
        return review_id

    def add_reviews(self, reviews: list[NewReview]) -> list[UUID]:
        review_ids: list[UUID] = []
        with self.connection() as conn:
            for review in reviews:
                rows = conn.execute(
                    INSERT_REVIEW,
                    (review.draft_id, review.reviewer, review.action, review.feedback),
                ).fetchall()
                review_ids.append(rows[0][0])
        return review_ids

    def add_products(self, drafts: list[DraftRow]) -> None:
        if not drafts:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO cq_product (cq_id, paragraph_id, question, answer) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (cq_id) DO NOTHING",
                [
                    (draft.draft_id, draft.paragraph_id, draft.question, draft.answer)
                    for draft in drafts
                ],
            )

    def products(self, document_id: UUID) -> list[ProductRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(ProductRow)) as cursor:
            cursor.execute(
                "SELECT c.* FROM cq_product c JOIN paragraph p USING (paragraph_id) "
                "JOIN cq_draft d ON d.draft_id = c.cq_id "
                "WHERE p.document_id = %s ORDER BY p.seq, d.created_at, c.cq_id",
                (document_id,),
            )
            return cursor.fetchall()

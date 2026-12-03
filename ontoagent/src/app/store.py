import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cached_property
from uuid import UUID

import psycopg
from psycopg.rows import class_row
from psycopg_pool import ConnectionPool

from app.config import DB_CONNECT_TIMEOUT_SECONDS, DB_POOL_MAX_SIZE, KIND_PREDICATE, KIND_TERM
from app.models import (
    ClusterBatch,
    ClusterKindRow,
    ClusterMemberRow,
    ClusterName,
    ClusterWordRow,
    ConceptKindRow,
    ConceptSourceRow,
    ConceptTripleBatch,
    CqProductRow,
    EntityParagraph,
    GrayPairRow,
    LexiconBatch,
    NewSelection,
    NewTripleReview,
    NodeRelationRow,
    NodeRow,
    ParagraphRow,
    ParagraphTriple,
    SelectionRow,
    SnapshotBatch,
    StructureBatch,
    TboxDraftBatch,
    TripleDefinition,
    TripleDraftRow,
    TripleKindRow,
    TripleProductRow,
    TripleReviewRow,
    UnmappedRow,
    VerificationBatch,
    VerificationRow,
    WordRow,
)
from conceptualizer.config import WORD_COMPOUND
from conceptualizer.models import ListedWord, SlotText, SourcedWord, TermPair
from tboxcraft.models import DraftEdge, DraftEntity, DraftProperty, TboxDraft
from terminologizer.models import Triples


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

    def paragraphs(self, document_id: UUID) -> list[ParagraphRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(ParagraphRow)) as cursor:
            cursor.execute(
                "SELECT paragraph_id, document_id, seq, heading_path, pages, text "
                "FROM paragraph WHERE document_id = %s ORDER BY seq",
                (document_id,),
            )
            return cursor.fetchall()

    def add_drafts(self, paragraph_id: UUID, mapped: Triples) -> None:
        """Stores one paragraph's drafts and unmapped spans in one transaction."""
        if not mapped.triples and not mapped.unmapped:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO triple_draft "
                "(paragraph_id, subject, predicate, object, annotation) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (paragraph_id, item.subject, item.predicate, item.object, item.annotation or "")
                    for item in mapped.triples
                ],
            )
            cursor.executemany(
                "INSERT INTO paragraph_unmapped (paragraph_id, position, span) VALUES (%s, %s, %s)",
                [(paragraph_id, position, span) for position, span in enumerate(mapped.unmapped)],
            )

    def mapped_paragraph_ids(self, document_id: UUID) -> set[UUID]:
        """Lists the paragraphs that stored a draft or an unmapped span.

        Returns:
            The paragraph ids, including those with only unmapped spans, such as a reference list.
        """
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT d.paragraph_id FROM triple_draft d "
                "JOIN paragraph p USING (paragraph_id) WHERE p.document_id = %s "
                "UNION "
                "SELECT u.paragraph_id FROM paragraph_unmapped u "
                "JOIN paragraph p USING (paragraph_id) WHERE p.document_id = %s",
                (document_id, document_id),
            ).fetchall()
        return {row[0] for row in rows}

    def drafts(self, document_id: UUID) -> list[TripleDraftRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(TripleDraftRow)) as cursor,
        ):
            cursor.execute(
                "SELECT d.* FROM triple_draft d JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY p.seq, d.created_at, d.draft_id",
                (document_id,),
            )
            return cursor.fetchall()

    def unmapped(self, document_id: UUID) -> list[UnmappedRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(UnmappedRow)) as cursor:
            cursor.execute(
                "SELECT u.paragraph_id, u.position, u.span FROM paragraph_unmapped u "
                "JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY p.seq, u.position",
                (document_id,),
            )
            return cursor.fetchall()

    def add_review(self, review: NewTripleReview) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO triple_review (draft_id, reviewer, action, feedback) "
                "VALUES (%s, %s, %s, %s)",
                (review.draft_id, review.reviewer, review.action, review.feedback),
            )

    def reviews(self, document_id: UUID) -> list[TripleReviewRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(TripleReviewRow)) as cursor,
        ):
            cursor.execute(
                "SELECT r.* FROM triple_review r JOIN triple_draft d USING (draft_id) "
                "JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY r.created_at, r.review_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_products(self, drafts: list[TripleDraftRow]) -> None:
        if not drafts:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO triple_product "
                "(triple_id, paragraph_id, subject, predicate, object, annotation) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (triple_id) DO NOTHING",
                [
                    (
                        item.draft_id,
                        item.paragraph_id,
                        item.subject,
                        item.predicate,
                        item.object,
                        item.annotation,
                    )
                    for item in drafts
                ],
            )

    def products(self, document_id: UUID) -> list[TripleProductRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(TripleProductRow)) as cursor,
        ):
            cursor.execute(
                "SELECT tp.* FROM triple_product tp "
                "JOIN triple_draft d ON d.draft_id = tp.triple_id "
                "JOIN paragraph p ON p.paragraph_id = tp.paragraph_id "
                "WHERE p.document_id = %s ORDER BY p.seq, d.created_at, tp.triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def cq_products(self, document_id: UUID) -> list[CqProductRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(CqProductRow)) as cursor:
            cursor.execute(
                "SELECT c.cq_id, c.paragraph_id, c.question, c.answer FROM cq_product c "
                "JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY p.seq, c.cq_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_selection(self, selection: NewSelection) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO concept_selection "
                "(round, paragraph_id, cq_id, chosen_ids, answer, used_ids, correct) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    selection.round,
                    selection.paragraph_id,
                    selection.cq_id,
                    selection.chosen_ids,
                    selection.answer,
                    selection.used_ids,
                    selection.correct,
                ),
            )

    def selections(self, document_id: UUID, round_name: str) -> list[SelectionRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(SelectionRow)) as cursor:
            cursor.execute(
                "SELECT s.* FROM concept_selection s JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s AND s.round = %s "
                "ORDER BY s.created_at, s.selection_id",
                (document_id, round_name),
            )
            return cursor.fetchall()

    def add_clusters(self, batch: ClusterBatch) -> None:
        """Stores the clusters and gray pairs of both kinds in one transaction."""
        cluster_rows = []
        member_rows = []
        gray_rows = []
        for kind, result in ((KIND_TERM, batch.terms), (KIND_PREDICATE, batch.predicates)):
            for cluster in result.clusters:
                cluster_id = uuid.uuid4()
                cluster_rows.append((cluster_id, batch.document_id, kind))
                member_rows.extend(
                    (cluster_id, item.word, item.occurrences) for item in cluster.members
                )
            gray_rows.extend(
                (batch.document_id, kind, item.first_word, item.second_word, item.cosine)
                for item in result.gray_pairs
            )
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_cluster (cluster_id, document_id, kind) VALUES (%s, %s, %s)",
                cluster_rows,
            )
            cursor.executemany(
                "INSERT INTO concept_cluster_member (cluster_id, word, occurrences) "
                "VALUES (%s, %s, %s)",
                member_rows,
            )
            cursor.executemany(
                "INSERT INTO concept_gray_pair "
                "(document_id, kind, first_word, second_word, cosine) "
                "VALUES (%s, %s, %s, %s, %s)",
                gray_rows,
            )

    def cluster_members(self, document_id: UUID) -> list[ClusterMemberRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ClusterMemberRow)) as cursor,
        ):
            cursor.execute(
                "SELECT c.cluster_id, c.kind, m.word, m.occurrences FROM concept_cluster c "
                "JOIN concept_cluster_member m USING (cluster_id) "
                'WHERE c.document_id = %s ORDER BY c.kind, c.cluster_id, m.word COLLATE "C"',
                (document_id,),
            )
            return cursor.fetchall()

    def gray_pairs(self, document_id: UUID) -> list[GrayPairRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(GrayPairRow)) as cursor:
            cursor.execute(
                "SELECT kind, first_word, second_word, cosine FROM concept_gray_pair "
                "WHERE document_id = %s ORDER BY kind, cosine DESC, first_word, second_word",
                (document_id,),
            )
            return cursor.fetchall()

    def add_name(self, name: ClusterName) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO concept_name (cluster_id, pref, alter, hidden) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (cluster_id) DO NOTHING",
                (name.cluster_id, name.pref, name.alter, name.hidden),
            )

    def names(self, document_id: UUID) -> list[ClusterName]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(ClusterName)) as cursor:
            cursor.execute(
                "SELECT n.* FROM concept_name n JOIN concept_cluster c USING (cluster_id) "
                "WHERE c.document_id = %s ORDER BY n.cluster_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_concept_triples(self, batch: ConceptTripleBatch) -> None:
        """Stores the merged triples and their sources in one transaction."""
        if not batch.triples:
            return
        triple_rows = []
        source_rows = []
        for triple in batch.triples:
            concept_triple_id = uuid.uuid4()
            triple_rows.append(
                (
                    concept_triple_id,
                    batch.document_id,
                    triple.subject,
                    triple.predicate,
                    triple.object,
                )
            )
            source_rows.extend((concept_triple_id, source_id) for source_id in triple.source_ids)
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_triple "
                "(concept_triple_id, document_id, subject, predicate, object) "
                "VALUES (%s, %s, %s, %s, %s)",
                triple_rows,
            )
            cursor.executemany(
                "INSERT INTO concept_triple_source (concept_triple_id, triple_id) VALUES (%s, %s)",
                source_rows,
            )

    def concept_triples(self, document_id: UUID) -> list[ParagraphTriple]:
        """Lists each concept triple once per paragraph its sources come from.

        Returns:
            Rows in paragraph order, then by subject, predicate and object.
        """
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ParagraphTriple)) as cursor,
        ):
            cursor.execute(
                "SELECT ct.concept_triple_id AS triple_id, tp.paragraph_id, "
                "ct.subject, ct.predicate, ct.object FROM concept_triple ct "
                "JOIN concept_triple_source s USING (concept_triple_id) "
                "JOIN triple_product tp ON tp.triple_id = s.triple_id "
                "JOIN paragraph p ON p.paragraph_id = tp.paragraph_id "
                "WHERE ct.document_id = %s "
                "GROUP BY ct.concept_triple_id, tp.paragraph_id, p.seq "
                "ORDER BY p.seq, ct.subject, ct.predicate, ct.object, ct.concept_triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def concept_sources(self, document_id: UUID) -> list[ConceptSourceRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ConceptSourceRow)) as cursor,
        ):
            cursor.execute(
                "SELECT s.concept_triple_id, s.triple_id FROM concept_triple_source s "
                "JOIN concept_triple ct USING (concept_triple_id) "
                "WHERE ct.document_id = %s ORDER BY s.concept_triple_id, s.triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_definitions(self, definitions: list[TripleDefinition]) -> None:
        """Stores the definitions of one paragraph's triples in one transaction."""
        if not definitions:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_definition (triple_id, definition) VALUES (%s, %s) "
                "ON CONFLICT (triple_id) DO NOTHING",
                [(item.triple_id, item.definition) for item in definitions],
            )

    def definitions(self, document_id: UUID) -> list[TripleDefinition]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(TripleDefinition)) as cursor,
        ):
            cursor.execute(
                "SELECT cd.triple_id, cd.definition FROM concept_definition cd "
                "JOIN triple_product tp USING (triple_id) "
                "JOIN triple_draft d ON d.draft_id = tp.triple_id "
                "JOIN paragraph p ON p.paragraph_id = tp.paragraph_id "
                "WHERE p.document_id = %s ORDER BY p.seq, d.created_at, tp.triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_paragraph_words(self, paragraph_id: UUID, words: list[ListedWord]) -> None:
        """Stores one paragraph's word list in list order in one transaction."""
        if not words:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_paragraph_word "
                "(paragraph_id, position, text, kind, head) VALUES (%s, %s, %s, %s, %s)",
                [
                    (paragraph_id, position, word.text, word.kind, word.head)
                    for position, word in enumerate(words)
                ],
            )

    def worded_paragraph_ids(self, document_id: UUID) -> set[UUID]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT w.paragraph_id FROM concept_paragraph_word w "
                "JOIN paragraph p USING (paragraph_id) WHERE p.document_id = %s",
                (document_id,),
            ).fetchall()
        return {row[0] for row in rows}

    def paragraph_words(self, document_id: UUID) -> list[SourcedWord]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(SourcedWord)) as cursor:
            cursor.execute(
                "SELECT w.paragraph_id, w.text, w.kind, w.head "
                "FROM concept_paragraph_word w JOIN paragraph p USING (paragraph_id) "
                "WHERE p.document_id = %s ORDER BY p.seq, w.position",
                (document_id,),
            )
            return cursor.fetchall()

    def words(self, document_id: UUID) -> list[WordRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(WordRow)) as cursor:
            cursor.execute(
                "SELECT word_id, key, text, kind, occurrences, head_word_id "
                "FROM concept_word WHERE document_id = %s ORDER BY key",
                (document_id,),
            )
            return cursor.fetchall()

    def triple_words(self, document_id: UUID) -> list[SlotText]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(SlotText)) as cursor:
            cursor.execute(
                "SELECT a.triple_id, a.side, w.text FROM concept_triple_word a "
                "JOIN concept_word w USING (word_id) WHERE w.document_id = %s "
                "ORDER BY a.triple_id, a.side",
                (document_id,),
            )
            return cursor.fetchall()

    def add_lexicon(self, batch: LexiconBatch) -> None:
        """Stores the entries, their paragraphs and the aligned slots in one transaction."""
        word_id_of = {entry.key: uuid.uuid4() for entry in batch.entries}
        word_rows = [
            (
                word_id_of[entry.key],
                batch.document_id,
                entry.key,
                entry.text,
                entry.kind,
                entry.occurrences,
                word_id_of.get(entry.head or ""),
            )
            for entry in batch.entries
        ]
        source_rows = []
        for entry in batch.entries:
            source_rows.extend(
                (word_id_of[entry.key], source.paragraph_id, source.occurrences)
                for source in entry.sources
            )
        slot_rows = [(slot.triple_id, slot.side, word_id_of[slot.key]) for slot in batch.slots]
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_word "
                "(word_id, document_id, key, text, kind, occurrences, head_word_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                word_rows,
            )
            cursor.executemany(
                "INSERT INTO concept_word_source (word_id, paragraph_id, occurrences) "
                "VALUES (%s, %s, %s)",
                source_rows,
            )
            cursor.executemany(
                "INSERT INTO concept_triple_word (triple_id, side, word_id) VALUES (%s, %s, %s)",
                slot_rows,
            )

    def kind_word_pairs(self, document_id: UUID) -> list[TermPair]:
        """Pairs the text of each compound entry with the text of its head entry.

        Returns:
            Distinct (child, parent) entry texts in text order.
        """
        with self.connection() as conn, conn.cursor(row_factory=class_row(TermPair)) as cursor:
            cursor.execute(
                "SELECT DISTINCT w.text AS child, h.text AS parent FROM concept_word w "
                "JOIN concept_word h ON h.word_id = w.head_word_id "
                "WHERE w.document_id = %s AND w.kind = %s ORDER BY child, parent",
                (document_id, WORD_COMPOUND),
            )
            return cursor.fetchall()

    def add_structure(self, batch: StructureBatch) -> None:
        """Stores the nodes and their relations in one transaction."""
        node_ids = [uuid.uuid4() for _ in batch.structure.nodes]
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_node (node_id, document_id, terms, cq_ids) "
                "VALUES (%s, %s, %s, %s)",
                [
                    (node_id, batch.document_id, node.terms, node.cq_ids)
                    for node_id, node in zip(node_ids, batch.structure.nodes, strict=True)
                ],
            )
            cursor.executemany(
                "INSERT INTO concept_node_relation "
                "(first_node_id, second_node_id, relation, cq_ids) VALUES (%s, %s, %s, %s)",
                [
                    (node_ids[item.first], node_ids[item.second], item.relation, item.cq_ids)
                    for item in batch.structure.relations
                ],
            )

    def nodes(self, document_id: UUID) -> list[NodeRow]:
        with self.connection() as conn, conn.cursor(row_factory=class_row(NodeRow)) as cursor:
            cursor.execute(
                "SELECT node_id, terms, cq_ids FROM concept_node WHERE document_id = %s "
                "ORDER BY cardinality(cq_ids) DESC, terms[1]",
                (document_id,),
            )
            return cursor.fetchall()

    def node_relations(self, document_id: UUID) -> list[NodeRelationRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(NodeRelationRow)) as cursor,
        ):
            cursor.execute(
                "SELECT r.* FROM concept_node_relation r "
                "JOIN concept_node n ON n.node_id = r.first_node_id "
                "WHERE n.document_id = %s "
                "ORDER BY r.relation, r.first_node_id, r.second_node_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_triple_kinds(self, kinds: list[TripleKindRow]) -> None:
        """Stores the kinds of one paragraph's triples in one transaction."""
        if not kinds:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_triple_kind (triple_id, kind) VALUES (%s, %s) "
                "ON CONFLICT (triple_id) DO NOTHING",
                [(item.triple_id, item.kind) for item in kinds],
            )

    def triple_kinds(self, document_id: UUID) -> list[TripleKindRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(TripleKindRow)) as cursor,
        ):
            cursor.execute(
                "SELECT k.triple_id, k.kind FROM concept_triple_kind k "
                "JOIN triple_product tp USING (triple_id) "
                "JOIN triple_draft d ON d.draft_id = tp.triple_id "
                "JOIN paragraph p ON p.paragraph_id = tp.paragraph_id "
                "WHERE p.document_id = %s ORDER BY p.seq, d.created_at, tp.triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def cluster_words(self, document_id: UUID) -> list[ClusterWordRow]:
        """Lists the members of the term clusters with the lexicon entry whose text they are.

        Returns:
            Rows by cluster id and then member, kind and head None for a member with no entry.

        Note:
            Entry texts are unique in a document because the key is a function of the text.
        """
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ClusterWordRow)) as cursor,
        ):
            cursor.execute(
                "SELECT m.cluster_id, m.word, w.kind, h.text AS head FROM concept_cluster c "
                "JOIN concept_cluster_member m USING (cluster_id) "
                "LEFT JOIN concept_word w ON w.document_id = c.document_id AND w.text = m.word "
                "LEFT JOIN concept_word h ON h.word_id = w.head_word_id "
                "WHERE c.document_id = %s AND c.kind = %s "
                'ORDER BY m.cluster_id, m.word COLLATE "C"',
                (document_id, KIND_TERM),
            )
            return cursor.fetchall()

    def concept_kinds(self, document_id: UUID) -> list[ConceptKindRow]:
        """Lists each concept triple once per labeled source, with that source's kind."""
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ConceptKindRow)) as cursor,
        ):
            cursor.execute(
                "SELECT ct.concept_triple_id, ct.subject, ct.predicate, ct.object, k.kind "
                "FROM concept_triple ct JOIN concept_triple_source s USING (concept_triple_id) "
                "JOIN concept_triple_kind k ON k.triple_id = s.triple_id "
                "WHERE ct.document_id = %s ORDER BY ct.concept_triple_id, s.triple_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_cluster_kinds(self, kinds: list[ClusterKindRow]) -> None:
        """Stores cluster kinds in one transaction, keeping a kind already stored."""
        if not kinds:
            return
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO concept_cluster_kind (cluster_id, kind, decided_by, rule) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (cluster_id) DO NOTHING",
                [(item.cluster_id, item.kind, item.decided_by, item.rule) for item in kinds],
            )

    def cluster_kinds(self, document_id: UUID) -> list[ClusterKindRow]:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(ClusterKindRow)) as cursor,
        ):
            cursor.execute(
                "SELECT k.cluster_id, k.kind, k.decided_by, k.rule FROM concept_cluster_kind k "
                "JOIN concept_cluster c USING (cluster_id) "
                "WHERE c.document_id = %s ORDER BY k.cluster_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_tbox_draft(self, batch: TboxDraftBatch) -> None:
        """Stores the draft entities, properties, edges and their sources in one transaction."""
        draft = batch.draft
        document_id = batch.document_id
        entity_sources = []
        for entity in draft.entities:
            entity_sources.extend((entity.entity_id, source) for source in entity.source_ids)
        property_sources = []
        for item in draft.properties:
            property_sources.extend((item.property_id, source) for source in item.source_ids)
        edge_sources = []
        for edge in draft.edges:
            edge_sources.extend((edge.edge_id, source) for source in edge.source_ids)
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO onto_entity_draft "
                "(entity_id, document_id, cluster_id, kind, pref, alter, hidden) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        entity.entity_id,
                        document_id,
                        entity.cluster_id,
                        entity.kind,
                        entity.pref,
                        entity.alter,
                        entity.hidden,
                    )
                    for entity in draft.entities
                ],
            )
            cursor.executemany(
                "INSERT INTO onto_property_draft (property_id, document_id, cluster_id, "
                "property_type, pref, alter, hidden, definition) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        item.property_id,
                        document_id,
                        item.cluster_id,
                        item.property_type,
                        item.pref,
                        item.alter,
                        item.hidden,
                        item.definition,
                    )
                    for item in draft.properties
                ],
            )
            cursor.executemany(
                "INSERT INTO onto_edge_draft (edge_id, document_id, relation, subject_entity_id, "
                "property_id, object_entity_id, object_text) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        edge.edge_id,
                        document_id,
                        edge.relation,
                        edge.subject_entity_id,
                        edge.property_id,
                        edge.object_entity_id,
                        edge.object_text,
                    )
                    for edge in draft.edges
                ],
            )
            cursor.executemany(
                "INSERT INTO onto_entity_source (entity_id, triple_id) VALUES (%s, %s)",
                entity_sources,
            )
            cursor.executemany(
                "INSERT INTO onto_property_source (property_id, triple_id) VALUES (%s, %s)",
                property_sources,
            )
            cursor.executemany(
                "INSERT INTO onto_edge_source (edge_id, triple_id) VALUES (%s, %s)", edge_sources
            )

    def tbox_draft(self, document_id: UUID) -> TboxDraft:
        """Reads the document's draft with the product triple ids of each row.

        Returns:
            Entities, properties and edges each by id, source ids sorted; all empty when the
            document has no draft.
        """
        with self.connection() as conn:
            entities = (
                conn.cursor(row_factory=class_row(DraftEntity))
                .execute(
                    "SELECT e.entity_id, e.cluster_id, e.kind, e.pref, e.alter, e.hidden, "
                    "coalesce(array_agg(s.triple_id ORDER BY s.triple_id) "
                    "FILTER (WHERE s.triple_id IS NOT NULL), '{}') AS source_ids "
                    "FROM onto_entity_draft e LEFT JOIN onto_entity_source s USING (entity_id) "
                    "WHERE e.document_id = %s GROUP BY e.entity_id ORDER BY e.entity_id",
                    (document_id,),
                )
                .fetchall()
            )
            properties = (
                conn.cursor(row_factory=class_row(DraftProperty))
                .execute(
                    "SELECT p.property_id, p.cluster_id, p.property_type, p.pref, p.alter, "
                    "p.hidden, p.definition, "
                    "coalesce(array_agg(s.triple_id ORDER BY s.triple_id) "
                    "FILTER (WHERE s.triple_id IS NOT NULL), '{}') AS source_ids "
                    "FROM onto_property_draft p "
                    "LEFT JOIN onto_property_source s USING (property_id) "
                    "WHERE p.document_id = %s GROUP BY p.property_id ORDER BY p.property_id",
                    (document_id,),
                )
                .fetchall()
            )
            edges = (
                conn.cursor(row_factory=class_row(DraftEdge))
                .execute(
                    "SELECT g.edge_id, g.relation, g.subject_entity_id, g.property_id, "
                    "g.object_entity_id, g.object_text, "
                    "coalesce(array_agg(s.triple_id ORDER BY s.triple_id) "
                    "FILTER (WHERE s.triple_id IS NOT NULL), '{}') AS source_ids "
                    "FROM onto_edge_draft g LEFT JOIN onto_edge_source s USING (edge_id) "
                    "WHERE g.document_id = %s GROUP BY g.edge_id ORDER BY g.edge_id",
                    (document_id,),
                )
                .fetchall()
            )
        return TboxDraft(entities=entities, properties=properties, edges=edges)

    def entity_paragraphs(self, document_id: UUID) -> list[EntityParagraph]:
        """Lists the paragraphs of the lexicon entries whose text is a word of a draft entity.

        Returns:
            Distinct (entity, paragraph) rows by entity id and paragraph id.
        """
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(EntityParagraph)) as cursor,
        ):
            cursor.execute(
                "SELECT DISTINCT e.entity_id, s.paragraph_id FROM onto_entity_draft e "
                "JOIN concept_cluster_member m USING (cluster_id) "
                "JOIN concept_word w ON w.document_id = e.document_id AND w.text = m.word "
                "JOIN concept_word_source s USING (word_id) "
                "WHERE e.document_id = %s ORDER BY e.entity_id, s.paragraph_id",
                (document_id,),
            )
            return cursor.fetchall()

    def add_verification(self, batch: VerificationBatch) -> None:
        result = batch.verification
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO onto_verification "
                "(document_id, passed, syntax_ok, punning_ok, consistent, report) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    batch.document_id,
                    result.passed,
                    result.syntax_ok,
                    result.punning_ok,
                    result.consistent,
                    result.report.model_dump_json(),
                ),
            )

    def latest_verification(self, document_id: UUID) -> VerificationRow | None:
        with (
            self.connection() as conn,
            conn.cursor(row_factory=class_row(VerificationRow)) as cursor,
        ):
            cursor.execute(
                "SELECT verification_id, passed FROM onto_verification WHERE document_id = %s "
                "ORDER BY created_at DESC, verification_id LIMIT 1",
                (document_id,),
            )
            return cursor.fetchone()

    def promote_tbox(self, batch: SnapshotBatch) -> UUID:
        """Stores the Turtle as a new snapshot and copies the draft under it in one transaction.

        Returns:
            The new snapshot id.
        """
        snapshot_id = uuid.uuid4()
        graphs = batch.graphs
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO onto_snapshot "
                "(snapshot_id, document_id, base_iri, tbox_ttl, abox_ttl, prov_ttl, derived_ttl) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    snapshot_id,
                    batch.document_id,
                    batch.base_iri,
                    graphs.tbox_ttl,
                    graphs.abox_ttl,
                    graphs.prov_ttl,
                    graphs.derived_ttl,
                ),
            )
            cursor.execute(
                "INSERT INTO onto_entity "
                "(snapshot_id, entity_id, document_id, cluster_id, kind, pref, alter, hidden) "
                "SELECT %s, entity_id, document_id, cluster_id, kind, pref, alter, hidden "
                "FROM onto_entity_draft WHERE document_id = %s",
                (snapshot_id, batch.document_id),
            )
            cursor.execute(
                "INSERT INTO onto_property (snapshot_id, property_id, document_id, cluster_id, "
                "property_type, pref, alter, hidden, definition) "
                "SELECT %s, property_id, document_id, cluster_id, property_type, pref, alter, "
                "hidden, definition FROM onto_property_draft WHERE document_id = %s",
                (snapshot_id, batch.document_id),
            )
            cursor.execute(
                "INSERT INTO onto_edge (snapshot_id, edge_id, document_id, relation, "
                "subject_entity_id, property_id, object_entity_id, object_text) "
                "SELECT %s, edge_id, document_id, relation, subject_entity_id, property_id, "
                "object_entity_id, object_text FROM onto_edge_draft WHERE document_id = %s",
                (snapshot_id, batch.document_id),
            )
        return snapshot_id

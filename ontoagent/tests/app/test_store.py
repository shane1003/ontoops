import uuid

import psycopg
import pytest
from app_factory import (
    CONDUCTS,
    HEADING_PATH,
    MAIN_BATTLE_AREA,
    MISATTACHED,
    PAGES,
    PURPOSE,
    PURPOSE_CQ,
    ROLE,
    SECURITY_ZONE,
    ParagraphContent,
    classified_document,
    document_with,
    document_with_content,
    document_with_drafts,
)
from fake_chat import ACCEPT_OUTPUT, COVERING_FORCE, REFERENCE_SPANS

from app.config import (
    ACTION_ACCEPT,
    KIND_PREDICATE,
    KIND_TERM,
    REVIEWER_GROUNDED,
    ROUND_CONCEPT,
    ROUND_SOURCE,
)
from app.models import (
    ClusterBatch,
    ClusterKindRow,
    ClusterName,
    ConceptTripleBatch,
    LexiconBatch,
    NewSelection,
    NewTripleReview,
    SnapshotBatch,
    StructureBatch,
    TboxDraftBatch,
    TripleDefinition,
    TripleKindRow,
    VerificationBatch,
)
from app.schema import create_schema
from app.store import Store
from conceptualizer.config import RELATION_CONTAINS, RELATION_KIND_OF, RELATION_SHARES, TAU_LOW
from conceptualizer.lexicon import align_slots, reduce_words
from conceptualizer.models import (
    GrayPair,
    ListedTriple,
    ListedWord,
    MergedTriple,
    NodeRelation,
    SourcedWord,
    TermNode,
    TermPair,
    TermStructure,
    WordCluster,
    WordClusters,
    WordCount,
    WordKind,
)
from tboxcraft.models import (
    DraftEdge,
    DraftEntity,
    DraftProperty,
    TboxDraft,
    TboxGraphs,
    Verification,
    VerificationReport,
)
from terminologizer.models import GroundedVerdict, Triple, Triples


def test_paragraphs_reads_the_contract_columns_in_seq_order(store: Store) -> None:
    document_id = document_with(store, ("First.", "Second."))
    rows = store.paragraphs(document_id)
    assert [row.text for row in rows] == ["First.", "Second."], f"texts were {rows}"
    assert rows[0].heading_path == HEADING_PATH, f"heading_path was {rows[0].heading_path}"
    assert rows[0].pages == PAGES, f"pages were {rows[0].pages}"
    assert rows[1].seq == 1, f"second seq was {rows[1].seq}"


def test_paragraphs_is_empty_for_an_unknown_document(store: Store) -> None:
    rows = store.paragraphs(uuid.uuid4())
    assert rows == [], f"expected no paragraphs, got {rows}"


def test_add_drafts_keeps_order_and_provenance(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    store.add_drafts(paragraph_id, Triples(triples=[SECURITY_ZONE, MAIN_BATTLE_AREA]))
    rows = store.drafts(document_id)
    stored = [(row.subject, row.predicate, row.object) for row in rows]
    expected = [
        (item.subject, item.predicate, item.object) for item in (SECURITY_ZONE, MAIN_BATTLE_AREA)
    ]
    assert stored == expected, f"stored triples were {stored}"
    assert all(row.paragraph_id == paragraph_id for row in rows), "a triple lost its paragraph_id"


def test_add_drafts_with_no_triples_writes_nothing(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    store.add_drafts(store.paragraphs(document_id)[0].paragraph_id, Triples(triples=[]))
    rows = store.drafts(document_id)
    assert rows == [], f"expected no triples, got {rows}"
    spans = store.unmapped(document_id)
    assert spans == [], f"expected no spans, got {spans}"


def test_add_drafts_stores_annotation_and_unmapped_in_order(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    mapped = Triples(triples=[COVERING_FORCE, SECURITY_ZONE], unmapped=list(REFERENCE_SPANS))
    store.add_drafts(paragraph_id, mapped)
    annotations = [row.annotation for row in store.drafts(document_id)]
    expected = [COVERING_FORCE.annotation, ""]
    assert annotations == expected, f"annotations were {annotations}"
    spans = store.unmapped(document_id)
    assert [row.span for row in spans] == list(REFERENCE_SPANS), f"spans were {spans}"
    positions = [row.position for row in spans]
    assert positions == list(range(len(REFERENCE_SPANS))), f"positions were {positions}"
    assert all(row.paragraph_id == paragraph_id for row in spans), "a span lost its paragraph_id"


def test_add_drafts_stores_unmapped_without_triples(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    store.add_drafts(paragraph_id, Triples(triples=[], unmapped=list(REFERENCE_SPANS)))
    drafts = store.drafts(document_id)
    assert drafts == [], f"expected no drafts, got {drafts}"
    spans = [row.span for row in store.unmapped(document_id)]
    assert spans == list(REFERENCE_SPANS), f"spans were {spans}"


def test_add_drafts_stores_nothing_when_its_spans_conflict(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    spans = list(REFERENCE_SPANS)
    store.add_drafts(paragraph_id, Triples(triples=[SECURITY_ZONE], unmapped=spans))
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.add_drafts(paragraph_id, Triples(triples=[MAIN_BATTLE_AREA], unmapped=spans))
    subjects = [row.subject for row in store.drafts(document_id)]
    assert subjects == [SECURITY_ZONE.subject], f"subjects were {subjects}"


def test_unmapped_ignores_other_documents(store: Store) -> None:
    first_document = document_with(store, ("First.",))
    second_document = document_with(store, ("Second.",))
    second_paragraph = store.paragraphs(second_document)[0].paragraph_id
    store.add_drafts(second_paragraph, Triples(triples=[], unmapped=list(REFERENCE_SPANS)))
    spans = store.unmapped(first_document)
    assert spans == [], f"spans leaked across documents: {spans}"


def test_mapped_paragraph_ids_lists_paragraphs_with_drafts_or_unmapped_spans(
    store: Store,
) -> None:
    document_id = document_with(store, ("First.", "Second.", "Third."))
    first, second, _ = store.paragraphs(document_id)
    store.add_drafts(first.paragraph_id, Triples(triples=[SECURITY_ZONE]))
    store.add_drafts(second.paragraph_id, Triples(triples=[], unmapped=list(REFERENCE_SPANS)))
    mapped = store.mapped_paragraph_ids(document_id)
    expected = {first.paragraph_id, second.paragraph_id}
    assert mapped == expected, f"mapped ids were {mapped}"


def test_mapped_paragraph_ids_ignores_other_documents(store: Store) -> None:
    first_document = document_with(store, ("First.",))
    second_document = document_with(store, ("Second.",))
    second_paragraph = store.paragraphs(second_document)[0].paragraph_id
    store.add_drafts(
        second_paragraph, Triples(triples=[SECURITY_ZONE], unmapped=list(REFERENCE_SPANS))
    )
    mapped = store.mapped_paragraph_ids(first_document)
    assert mapped == set(), f"mapped ids leaked across documents: {mapped}"


def test_create_schema_runs_twice(store: Store) -> None:
    document_id = document_with(store, ("First.",))
    create_schema(store.conninfo)
    rows = store.drafts(document_id)
    assert rows == [], f"expected no triples after a second create_schema, got {rows}"


REASON = GroundedVerdict.model_validate_json(ACCEPT_OUTPUT).reason


def accept(draft_id: uuid.UUID) -> NewTripleReview:
    return NewTripleReview(
        draft_id=draft_id, reviewer=REVIEWER_GROUNDED, action=ACTION_ACCEPT, feedback=REASON
    )


def test_add_review_is_read_back_with_its_draft(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    draft_id = store.drafts(document_id)[0].draft_id
    store.add_review(accept(draft_id))
    reviews = store.reviews(document_id)
    stored = [(row.draft_id, row.reviewer, row.action, row.feedback) for row in reviews]
    expected = [(draft_id, REVIEWER_GROUNDED, ACTION_ACCEPT, REASON)]
    assert stored == expected, f"reviews were {stored}"


def test_reviews_ignore_other_documents(store: Store) -> None:
    first_document = document_with_drafts(store, [SECURITY_ZONE])
    second_document = document_with_drafts(store, [MISATTACHED])
    store.add_review(accept(store.drafts(second_document)[0].draft_id))
    reviews = store.reviews(first_document)
    assert reviews == [], f"reviews leaked across documents: {reviews}"


def test_add_products_copies_the_draft_with_its_paragraph(store: Store) -> None:
    document_id = document_with_drafts(store, [COVERING_FORCE, MAIN_BATTLE_AREA])
    drafts = store.drafts(document_id)
    store.add_products(drafts)
    products = store.products(document_id)
    stored = [
        (row.triple_id, row.paragraph_id, row.subject, row.predicate, row.object, row.annotation)
        for row in products
    ]
    expected = [
        (row.draft_id, row.paragraph_id, row.subject, row.predicate, row.object, row.annotation)
        for row in drafts
    ]
    assert stored == expected, f"products were {stored}"


def test_add_products_twice_keeps_one_row_per_draft(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE, MAIN_BATTLE_AREA])
    drafts = store.drafts(document_id)
    store.add_products(drafts)
    store.add_products(drafts)
    products = store.products(document_id)
    assert len(products) == len(drafts), f"products were {products}"


def test_add_products_with_no_drafts_writes_nothing(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    store.add_products([])
    products = store.products(document_id)
    assert products == [], f"expected no products, got {products}"


def test_products_ignore_other_documents(store: Store) -> None:
    first_document = document_with_drafts(store, [SECURITY_ZONE])
    second_document = document_with_drafts(store, [MAIN_BATTLE_AREA])
    store.add_products(store.drafts(second_document))
    products = store.products(first_document)
    assert products == [], f"products leaked across documents: {products}"


def test_create_schema_adds_review_tables_beside_a_populated_draft_table(store: Store) -> None:
    document_id = document_with_drafts(store, [SECURITY_ZONE])
    with store.connection() as conn:
        conn.execute(
            "DROP TABLE concept_triple_word, concept_definition, concept_triple_source, "
            "concept_triple_kind, onto_entity_source, onto_property_source, onto_edge_source, "
            "triple_product, triple_review"
        )
    create_schema(store.conninfo)
    assert len(store.drafts(document_id)) == 1, "the draft row did not survive"
    assert store.reviews(document_id) == [], "reviews were not empty"
    assert store.products(document_id) == [], "products were not empty"


def test_create_schema_needs_no_paragraph_table(store: Store) -> None:
    # The DROP fails while any ontoagent table still references paragraph.
    with store.connection() as conn:
        conn.execute("DROP TABLE cq_product, paragraph")
    create_schema(store.conninfo)
    with store.connection() as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema() "
            "AND table_name IN ('paragraph', 'triple_product')"
        ).fetchall()
    assert rows == [("triple_product",)], f"tables without paragraph were {rows}"


# A second run must change nothing.


def test_cq_products_reads_the_contract_columns_in_paragraph_order(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    rows = store.cq_products(document_id)
    questions = [row.question for row in rows]
    expected = [PURPOSE.cqs[0].question, ROLE.cqs[0].question]
    assert questions == expected, f"questions were {questions}"
    assert rows[0].answer == PURPOSE_CQ.answer, f"answer was {rows[0].answer}"


def test_cq_products_ignore_other_documents(store: Store) -> None:
    first_document = document_with_content(store, [PURPOSE])
    document_with_content(store, [ROLE])
    rows = store.cq_products(first_document)
    assert [row.question for row in rows] == [PURPOSE_CQ.question], f"cqs leaked: {rows}"


def test_selections_are_read_back_per_round(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    cq = store.cq_products(document_id)[0]
    chosen = [uuid.uuid4()]
    for round_name in (ROUND_SOURCE, ROUND_CONCEPT):
        selection = NewSelection(
            round=round_name,
            paragraph_id=cq.paragraph_id,
            cq_id=cq.cq_id,
            chosen_ids=chosen,
            answer="To envision a desired future.",
            used_ids=chosen,
            correct=True,
        )
        store.add_selection(selection)
    rows = store.selections(document_id, ROUND_SOURCE)
    assert [row.round for row in rows] == [ROUND_SOURCE], f"rounds were {rows}"
    assert rows[0].chosen_ids == chosen, f"chosen_ids were {rows[0].chosen_ids}"
    stored = (rows[0].answer, rows[0].used_ids, rows[0].correct)
    assert stored == ("To envision a desired future.", chosen, True), f"stored {stored}"


def test_a_selection_without_an_answer_reads_back_none(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    cq = store.cq_products(document_id)[0]
    selection = NewSelection(
        round=ROUND_SOURCE,
        paragraph_id=cq.paragraph_id,
        cq_id=cq.cq_id,
        chosen_ids=[],
        answer=None,
        used_ids=[],
        correct=False,
    )
    store.add_selection(selection)
    (row,) = store.selections(document_id, ROUND_SOURCE)
    assert row.answer is None, f"answer was {row.answer!r}"
    assert (row.chosen_ids, row.used_ids, row.correct) == ([], [], False), f"row {row}"


COMMANDERS = WordCount(word="Commanders", occurrences=1)
COMMANDER = WordCount(word="commander", occurrences=1)
CONDUCT = WordCount(word="conduct", occurrences=1)
NEAR_MISS = GrayPair(first_word="Commanders", second_word="staff", cosine=TAU_LOW)


def test_add_clusters_stores_members_and_gray_pairs_per_kind(store: Store) -> None:
    document_id = uuid.uuid4()
    terms = WordClusters(
        clusters=[WordCluster(members=[COMMANDERS, COMMANDER])], gray_pairs=[NEAR_MISS]
    )
    predicates = WordClusters(clusters=[WordCluster(members=[CONDUCT])], gray_pairs=[])
    store.add_clusters(ClusterBatch(document_id=document_id, terms=terms, predicates=predicates))
    members = [(row.kind, row.word) for row in store.cluster_members(document_id)]
    expected = [(KIND_PREDICATE, "conduct"), (KIND_TERM, "Commanders"), (KIND_TERM, "commander")]
    assert members == expected, f"members were {members}"
    gray = [(row.kind, row.cosine) for row in store.gray_pairs(document_id)]
    assert gray == [(KIND_TERM, TAU_LOW)], f"gray pairs were {gray}"


def test_add_name_twice_keeps_the_first(store: Store) -> None:
    document_id = uuid.uuid4()
    terms = WordClusters(clusters=[WordCluster(members=[COMMANDERS, COMMANDER])], gray_pairs=[])
    empty = WordClusters(clusters=[], gray_pairs=[])
    store.add_clusters(ClusterBatch(document_id=document_id, terms=terms, predicates=empty))
    cluster_id = store.cluster_members(document_id)[0].cluster_id
    first = ClusterName(cluster_id=cluster_id, pref="Commanders", alter=["commander"], hidden=[])
    second = ClusterName(cluster_id=cluster_id, pref="commander", alter=["Commanders"], hidden=[])
    store.add_name(first)
    store.add_name(second)
    assert store.names(document_id) == [first], f"names were {store.names(document_id)}"


def test_concept_triples_list_a_merged_triple_once_per_source_paragraph(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    products = store.products(document_id)
    sources = [item for item in products if item.predicate == CONDUCTS.predicate]
    merged = MergedTriple(
        subject="Commanders",
        predicate="conduct",
        object="planning",
        source_ids=[item.triple_id for item in sources],
    )
    store.add_concept_triples(ConceptTripleBatch(document_id=document_id, triples=[merged]))
    rows = store.concept_triples(document_id)
    assert len({row.triple_id for row in rows}) == 1, f"ids were {rows}"
    assert [row.paragraph_id for row in rows] == [item.paragraph_id for item in sources], (
        f"paragraphs were {[row.paragraph_id for row in rows]}"
    )
    stored = {row.triple_id for row in store.concept_sources(document_id)}
    assert stored == set(merged.source_ids), f"sources were {stored}"


def test_add_concept_triples_with_none_writes_nothing(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    store.add_concept_triples(ConceptTripleBatch(document_id=document_id, triples=[]))
    assert store.concept_triples(document_id) == [], "concept triples were written"


def test_add_structure_stores_nodes_and_relations(store: Store) -> None:
    document_id = uuid.uuid4()
    broad, narrow = uuid.uuid4(), uuid.uuid4()
    structure = TermStructure(
        nodes=[
            TermNode(terms=["Commanders"], cq_ids=[broad, narrow]),
            TermNode(terms=["planning"], cq_ids=[narrow]),
        ],
        relations=[NodeRelation(first=0, second=1, relation=RELATION_CONTAINS, cq_ids=[narrow])],
    )
    store.add_structure(StructureBatch(document_id=document_id, structure=structure))
    nodes = store.nodes(document_id)
    assert [node.terms for node in nodes] == [["Commanders"], ["planning"]], f"nodes were {nodes}"
    (relation,) = store.node_relations(document_id)
    assert (relation.first_node_id, relation.second_node_id) == (
        nodes[0].node_id,
        nodes[1].node_id,
    ), f"relation was {relation}"


def test_add_definitions_is_read_back_in_product_order(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    rows = store.products(document_id)
    store.add_definitions(
        [
            TripleDefinition(
                triple_id=row.triple_id, definition=f"The subject {row.predicate} the object."
            )
            for row in reversed(rows)
        ]
    )
    stored = store.definitions(document_id)
    assert [row.triple_id for row in stored] == [row.triple_id for row in rows], f"{stored}"
    texts = [row.definition for row in stored]
    expected = [f"The subject {row.predicate} the object." for row in rows]
    assert texts == expected, f"definitions were {texts}"


def test_add_definitions_twice_keeps_the_first(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    triple_id = store.products(document_id)[0].triple_id
    first = "The subject carries out the object."
    store.add_definitions([TripleDefinition(triple_id=triple_id, definition=first)])
    store.add_definitions([TripleDefinition(triple_id=triple_id, definition="Another text.")])
    stored = store.definitions(document_id)
    assert [row.definition for row in stored] == [first], f"definitions {stored}"


def test_add_definitions_with_none_writes_nothing(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    store.add_definitions([])
    stored = store.definitions(document_id)
    assert stored == [], f"definitions were {stored}"


def test_definitions_ignore_other_documents(store: Store) -> None:
    first_document = document_with_content(store, [PURPOSE])
    second_document = document_with_content(store, [ROLE])
    for document_id in (first_document, second_document):
        triple_id = store.products(document_id)[0].triple_id
        store.add_definitions([TripleDefinition(triple_id=triple_id, definition="Defined.")])
    stored = store.definitions(first_document)
    expected = [store.products(first_document)[0].triple_id]
    assert [row.triple_id for row in stored] == expected, f"definitions were {stored}"


PLANNING_WORD = ListedWord(text="planning", kind="term")
STAFF_WORD = ListedWord(text="staff", kind="noun")
ATTACK = ParagraphContent(
    text="A deliberate attack is an attack the commander plans in detail.",
    triples=[Triple(subject="deliberate attack", predicate="be", object="attack")],
    cqs=[],
)
ATTACK_SPELLINGS = ParagraphContent(
    text="Commanders plan attacks in detail.",
    triples=[Triple(subject="Commanders", predicate="plan", object="Attacks")],
    cqs=[],
)


def attack_lexicon(store: Store, kind: WordKind) -> uuid.UUID:
    """Stores ATTACK and a lexicon where deliberate attack, of this kind, heads to attack."""
    document_id = document_with_content(store, [ATTACK])
    (product,) = store.products(document_id)
    listed = ListedTriple.model_validate(product.model_dump())
    words = [
        ListedWord(text="deliberate attack", kind=kind, head="attack"),
        ListedWord(text="attack", kind="term"),
    ]
    entries = reduce_words(
        [SourcedWord(paragraph_id=product.paragraph_id, **word.model_dump()) for word in words]
    )
    slots = align_slots(entries, [listed])
    store.add_lexicon(LexiconBatch(document_id=document_id, entries=entries, slots=slots))
    return document_id


def test_add_paragraph_words_is_read_back_in_paragraph_order(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    purpose, role = store.paragraphs(document_id)
    store.add_paragraph_words(role.paragraph_id, [STAFF_WORD])
    store.add_paragraph_words(purpose.paragraph_id, [PLANNING_WORD])
    stored = store.paragraph_words(document_id)
    assert [row.paragraph_id for row in stored] == [
        purpose.paragraph_id,
        role.paragraph_id,
    ], f"paragraph order was {stored}"
    assert [row.text for row in stored] == ["planning", "staff"], f"words were {stored}"
    worded = store.worded_paragraph_ids(document_id)
    assert worded == {purpose.paragraph_id, role.paragraph_id}, f"worded were {worded}"


def test_add_paragraph_words_with_none_writes_nothing(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    store.add_paragraph_words(store.paragraphs(document_id)[0].paragraph_id, [])
    worded = store.worded_paragraph_ids(document_id)
    assert worded == set(), f"worded were {worded}"


def test_paragraph_words_keep_the_head_the_model_gave(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    word = ListedWord(text="measures of performance", kind="other", head="measures")
    store.add_paragraph_words(store.paragraphs(document_id)[0].paragraph_id, [word])
    stored = [(row.text, row.kind, row.head) for row in store.paragraph_words(document_id)]
    expected = [("measures of performance", "other", "measures")]
    assert stored == expected, f"words were {stored}"


def test_add_lexicon_stores_entries_heads_sources_and_slots(store: Store) -> None:
    document_id = attack_lexicon(store, "compound")
    attack, deliberate = store.words(document_id)
    assert (attack.key, deliberate.key) == ("attack", "deliberate attack"), f"{attack} {deliberate}"
    assert deliberate.head_word_id == attack.word_id, f"head was {deliberate.head_word_id}"
    slots = [(row.side, row.text) for row in store.triple_words(document_id)]
    expected = [("object", attack.text), ("subject", deliberate.text)]
    assert slots == expected, f"slots were {slots}"


def test_add_lexicon_stores_the_head_of_an_other_entry(store: Store) -> None:
    document_id = attack_lexicon(store, "other")
    attack, deliberate = store.words(document_id)
    assert deliberate.kind == "other", f"kind was {deliberate.kind}"
    assert deliberate.head_word_id == attack.word_id, f"head was {deliberate.head_word_id}"


def test_triple_words_carry_the_entry_text_not_the_slot_spelling(store: Store) -> None:
    document_id = document_with_content(store, [ATTACK_SPELLINGS])
    (product,) = store.products(document_id)
    words = [ListedWord(text="attack", kind="term")]
    entries = reduce_words(
        [SourcedWord(paragraph_id=product.paragraph_id, **word.model_dump()) for word in words]
    )
    slots = align_slots(entries, [ListedTriple.model_validate(product.model_dump())])
    store.add_lexicon(LexiconBatch(document_id=document_id, entries=entries, slots=slots))
    texts = [(row.triple_id, row.side, row.text) for row in store.triple_words(document_id)]
    assert texts == [(product.triple_id, "object", "attack")], f"slots were {texts}"


def test_kind_word_pairs_pair_a_compound_with_its_head(store: Store) -> None:
    document_id = attack_lexicon(store, "compound")
    pairs = store.kind_word_pairs(document_id)
    expected = [TermPair(child="deliberate attack", parent="attack")]
    assert pairs == expected, f"pairs were {pairs}"


def test_kind_word_pairs_leave_out_an_other_word_with_a_head(store: Store) -> None:
    document_id = attack_lexicon(store, "other")
    pairs = store.kind_word_pairs(document_id)
    assert pairs == [], f"pairs were {pairs}"


def test_kind_word_pairs_leave_out_a_compound_without_a_head(store: Store) -> None:
    document_id = document_with_content(store, [ATTACK])
    (product,) = store.products(document_id)
    compound = ListedWord(text="deliberate attack", kind="compound", head="attack")
    entries = reduce_words(
        [SourcedWord(paragraph_id=product.paragraph_id, **compound.model_dump())]
    )
    store.add_lexicon(LexiconBatch(document_id=document_id, entries=entries, slots=[]))
    pairs = store.kind_word_pairs(document_id)
    assert pairs == [], f"pairs were {pairs}"


def test_node_relations_keep_kind_of_beside_shares_after_a_second_schema_run(
    store: Store,
) -> None:
    create_schema(store.conninfo)
    document_id = uuid.uuid4()
    shared = uuid.uuid4()
    structure = TermStructure(
        nodes=[
            TermNode(terms=["attack"], cq_ids=[shared]),
            TermNode(terms=["raid"], cq_ids=[shared]),
        ],
        relations=[
            NodeRelation(first=0, second=1, relation=RELATION_SHARES, cq_ids=[shared]),
            NodeRelation(first=0, second=1, relation=RELATION_KIND_OF, cq_ids=[]),
        ],
    )
    store.add_structure(StructureBatch(document_id=document_id, structure=structure))
    relations = sorted(row.relation for row in store.node_relations(document_id))
    assert relations == [RELATION_KIND_OF, RELATION_SHARES], f"relations were {relations}"


def test_add_triple_kinds_is_read_back_in_product_order(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    first, *_, last = store.products(document_id)
    store.add_triple_kinds([TripleKindRow(triple_id=last.triple_id, kind="extensional")])
    store.add_triple_kinds([TripleKindRow(triple_id=first.triple_id, kind="intensional")])
    stored = [(row.triple_id, row.kind) for row in store.triple_kinds(document_id)]
    expected = [(first.triple_id, "intensional"), (last.triple_id, "extensional")]
    assert stored == expected, f"kinds were {stored}"


def test_add_triple_kinds_twice_keeps_the_first(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE])
    triple_id = store.products(document_id)[0].triple_id
    store.add_triple_kinds([TripleKindRow(triple_id=triple_id, kind="intensional")])
    store.add_triple_kinds([TripleKindRow(triple_id=triple_id, kind="other")])
    kinds = [row.kind for row in store.triple_kinds(document_id)]
    assert kinds == ["intensional"], f"kinds were {kinds}"


def test_cluster_words_carry_the_entry_kind_and_head_text_of_term_members(store: Store) -> None:
    document_id = attack_lexicon(store, "compound")
    deliberate = WordCount(word="deliberate attack", occurrences=1)
    attack = WordCount(word="attack", occurrences=1)
    assault = WordCount(word="assault", occurrences=1)
    terms = WordClusters(
        clusters=[WordCluster(members=[deliberate]), WordCluster(members=[assault, attack])],
        gray_pairs=[],
    )
    predicates = WordClusters(clusters=[WordCluster(members=[CONDUCT])], gray_pairs=[])
    store.add_clusters(ClusterBatch(document_id=document_id, terms=terms, predicates=predicates))
    words = {(row.word, row.kind, row.head) for row in store.cluster_words(document_id)}
    expected = {
        ("deliberate attack", "compound", "attack"),
        ("attack", "term", None),
        ("assault", None, None),
    }
    assert words == expected, f"words were {words}"


def test_concept_kinds_list_a_concept_triple_once_per_labeled_source(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    sources = [row for row in store.products(document_id) if row.predicate == "conduct"]
    merged = MergedTriple(
        subject=CONDUCTS.subject,
        predicate=CONDUCTS.predicate,
        object=CONDUCTS.object,
        source_ids=[row.triple_id for row in sources],
    )
    store.add_concept_triples(ConceptTripleBatch(document_id=document_id, triples=[merged]))
    conducts, commander_conducts = sources
    store.add_triple_kinds(
        [
            TripleKindRow(triple_id=conducts.triple_id, kind="intensional"),
            TripleKindRow(triple_id=commander_conducts.triple_id, kind="extensional"),
        ]
    )
    rows = store.concept_kinds(document_id)
    assert len({row.concept_triple_id for row in rows}) == 1, f"rows were {rows}"
    kinds = sorted(row.kind for row in rows)
    assert kinds == ["extensional", "intensional"], f"kinds were {kinds}"
    assert {row.subject for row in rows} == {CONDUCTS.subject}, f"rows were {rows}"


def test_add_cluster_kinds_twice_keeps_the_first(store: Store) -> None:
    document_id = uuid.uuid4()
    terms = WordClusters(clusters=[WordCluster(members=[COMMANDERS])], gray_pairs=[])
    empty = WordClusters(clusters=[], gray_pairs=[])
    store.add_clusters(ClusterBatch(document_id=document_id, terms=terms, predicates=empty))
    cluster_id = store.cluster_members(document_id)[0].cluster_id
    first = ClusterKindRow(
        cluster_id=cluster_id, kind="class", decided_by="rule", rule="subject_intensional"
    )
    second = ClusterKindRow(
        cluster_id=cluster_id, kind="individual", decided_by="llm", rule="individual_category"
    )
    store.add_cluster_kinds([first])
    store.add_cluster_kinds([second])
    stored = store.cluster_kinds(document_id)
    assert stored == [first], f"cluster kinds were {stored}"


def route_draft(store: Store, document_id: uuid.UUID) -> TboxDraft:
    """A hand-made draft over classified_document's clusters and its require triple."""
    cluster_of = {row.word: row.cluster_id for row in store.cluster_members(document_id)}
    requires = next(
        row.triple_id for row in store.products(document_id) if row.predicate == "require"
    )
    wheeled, vehicle, road, cargo = (
        DraftEntity(
            entity_id=uuid.uuid4(),
            cluster_id=cluster_of[pref],
            kind="class",
            pref=pref,
            alter=[],
            hidden=[],
            source_ids=source_ids,
        )
        for pref, source_ids in [
            ("wheeled vehicle", [requires]),
            ("vehicle", []),
            ("road", [requires]),
            ("cargo", []),
        ]
    )
    require = DraftProperty(
        property_id=uuid.uuid4(),
        cluster_id=cluster_of["require"],
        property_type="object",
        pref="require",
        alter=["need"],
        hidden=[],
        definition="",
        source_ids=[requires],
    )
    asserts = DraftEdge(
        edge_id=uuid.uuid4(),
        relation="asserts",
        subject_entity_id=wheeled.entity_id,
        property_id=require.property_id,
        object_entity_id=road.entity_id,
        object_text=None,
        source_ids=[requires],
    )
    subclass = DraftEdge(
        edge_id=uuid.uuid4(),
        relation="subclass_of",
        subject_entity_id=wheeled.entity_id,
        property_id=None,
        object_entity_id=vehicle.entity_id,
        object_text=None,
        source_ids=[],
    )
    return TboxDraft(
        entities=[wheeled, vehicle, road, cargo], properties=[require], edges=[asserts, subclass]
    )


def test_add_tbox_draft_is_read_back_by_id_with_sources(store: Store) -> None:
    document_id = classified_document(store)
    draft = route_draft(store, document_id)
    store.add_tbox_draft(TboxDraftBatch(document_id=document_id, draft=draft))
    stored = store.tbox_draft(document_id)
    expected = TboxDraft(
        entities=sorted(draft.entities, key=lambda item: item.entity_id),
        properties=draft.properties,
        edges=sorted(draft.edges, key=lambda item: item.edge_id),
    )
    assert stored == expected, f"draft was {stored}"


def test_tbox_draft_is_empty_for_a_document_without_one(store: Store) -> None:
    stored = store.tbox_draft(classified_document(store))
    assert stored == TboxDraft(entities=[], properties=[], edges=[]), f"draft was {stored}"


def test_entity_paragraphs_follow_the_lexicon_entries_of_entity_words(store: Store) -> None:
    document_id = classified_document(store)
    draft = route_draft(store, document_id)
    store.add_tbox_draft(TboxDraftBatch(document_id=document_id, draft=draft))
    paragraph_id = store.paragraphs(document_id)[0].paragraph_id
    rows = [(row.entity_id, row.paragraph_id) for row in store.entity_paragraphs(document_id)]
    # cargo is no lexicon entry, so it has no word paragraph.
    expected = sorted(
        (entity.entity_id, paragraph_id) for entity in draft.entities if entity.pref != "cargo"
    )
    assert rows == expected, f"rows were {rows}"


# One document for the verification rows, so the helper and the test name the same one.
VERIFIED_DOCUMENT = uuid.UUID(int=7)


def verification(*, passed: bool) -> VerificationBatch:
    report = VerificationReport(
        syntax_error="", punned=[], reasoner_note="", oops_note="", pitfalls=[]
    )
    result = Verification(
        passed=passed, syntax_ok=True, punning_ok=passed, consistent=None, report=report
    )
    return VerificationBatch(document_id=VERIFIED_DOCUMENT, verification=result)


def test_latest_verification_is_the_last_stored(store: Store) -> None:
    document_id = VERIFIED_DOCUMENT
    assert store.latest_verification(document_id) is None, "a verification was found"
    store.add_verification(verification(passed=False))
    store.add_verification(verification(passed=True))
    latest = store.latest_verification(document_id)
    assert latest is not None, "no verification was found"
    assert latest.passed, f"latest was {latest}"


def test_promote_tbox_copies_the_draft_under_each_new_snapshot(store: Store) -> None:
    document_id = classified_document(store)
    draft = route_draft(store, document_id)
    store.add_tbox_draft(TboxDraftBatch(document_id=document_id, draft=draft))
    graphs = TboxGraphs(
        tbox_ttl="# tbox", abox_ttl="# abox", prov_ttl="# prov", derived_ttl="# derived"
    )
    batch = SnapshotBatch(
        document_id=document_id, base_iri="https://example.org/fleet/", graphs=graphs
    )
    first = store.promote_tbox(batch)
    second = store.promote_tbox(batch)
    assert first != second, "both promotions share one snapshot"
    with store.connection() as conn:
        snapshot = conn.execute(
            "SELECT base_iri, tbox_ttl, abox_ttl, prov_ttl, derived_ttl FROM onto_snapshot "
            "WHERE snapshot_id = %s",
            (first,),
        ).fetchone()
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM onto_entity WHERE snapshot_id = %s), "
            "(SELECT count(*) FROM onto_property WHERE snapshot_id = %s), "
            "(SELECT count(*) FROM onto_edge WHERE snapshot_id = %s)",
            (second, second, second),
        ).fetchone()
    expected = ("https://example.org/fleet/", "# tbox", "# abox", "# prov", "# derived")
    assert snapshot == expected, f"snapshot was {snapshot}"
    sizes = (len(draft.entities), len(draft.properties), len(draft.edges))
    assert counts == sizes, f"prod rows were {counts}"

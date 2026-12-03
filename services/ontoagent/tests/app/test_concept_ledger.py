import itertools
import uuid
from datetime import UTC, datetime, timedelta
from uuid import UUID

from app.concept_ledger import (
    concept_clusters,
    definition_jobs,
    group_clusters,
    kind_jobs,
    lexicon_jobs,
    naming_targets,
    renames,
    selection_jobs,
    support,
)
from app.config import KIND_PREDICATE, KIND_TERM, ROUND_SOURCE
from app.models import (
    ClassifyPlan,
    ClusterMemberRow,
    ClusterName,
    ClusterWordRow,
    ConceptKindRow,
    CqProductRow,
    LexiconPlan,
    ParagraphRow,
    ParagraphTriple,
    SelectionPlan,
    SelectionRow,
    StoredCluster,
)
from conceptualizer.models import ClusterWord, KindedTriple, SupportPair, TripleKind, WordCount

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
CLOCK = itertools.count()
PURPOSE_PARAGRAPH = uuid.uuid4()
ROLE_PARAGRAPH = uuid.uuid4()
PURPOSE_CQ = CqProductRow(
    cq_id=uuid.uuid4(),
    paragraph_id=PURPOSE_PARAGRAPH,
    question="Why do commanders conduct planning?",
    answer="To envision a desired future.",
)
ROLE_CQ = CqProductRow(
    cq_id=uuid.uuid4(),
    paragraph_id=ROLE_PARAGRAPH,
    question="Who conducts planning with the staff?",
    answer="The commander.",
)
CONDUCTS = ParagraphTriple(
    triple_id=uuid.uuid4(),
    paragraph_id=PURPOSE_PARAGRAPH,
    subject="Commanders",
    predicate="conduct",
    object="planning",
)
ENVISIONS = ParagraphTriple(
    triple_id=uuid.uuid4(),
    paragraph_id=PURPOSE_PARAGRAPH,
    subject="Commanders",
    predicate="envision",
    object="desired future",
)
STAFF_ASSISTS = ParagraphTriple(
    triple_id=uuid.uuid4(),
    paragraph_id=ROLE_PARAGRAPH,
    subject="staff",
    predicate="assist",
    object="commander",
)
PURPOSE_ROW = ParagraphRow(
    paragraph_id=PURPOSE_PARAGRAPH,
    document_id=uuid.uuid4(),
    seq=0,
    heading_path=["Chapter 2 Functional Tactics"],
    pages=[1],
    text="Commanders conduct planning to envision a desired future.",
)
ROLE_ROW = ParagraphRow(
    paragraph_id=ROLE_PARAGRAPH,
    document_id=PURPOSE_ROW.document_id,
    seq=1,
    heading_path=["Chapter 2 Functional Tactics"],
    pages=[1],
    text="The commander conducts planning with the staff.",
)
ANNOTATED_CONDUCTS = CONDUCTS.model_copy(update={"annotation": "planning as a staff activity"})
CONDUCTS_AS_BE = CONDUCTS.model_copy(update={"triple_id": uuid.uuid4(), "predicate": "be"})
PLAN = SelectionPlan(
    document_id=uuid.uuid4(),
    round=ROUND_SOURCE,
    cqs=[PURPOSE_CQ],
    triples=[CONDUCTS, ENVISIONS],
)


def selection(
    cq_id: UUID, chosen_ids: list[UUID], used_ids: list[UUID], *, correct: bool
) -> SelectionRow:
    return SelectionRow(
        selection_id=uuid.uuid4(),
        round=ROUND_SOURCE,
        paragraph_id=PURPOSE_PARAGRAPH,
        cq_id=cq_id,
        chosen_ids=chosen_ids,
        answer="To envision a desired future." if correct else None,
        used_ids=used_ids,
        correct=correct,
        created_at=EPOCH + timedelta(seconds=next(CLOCK)),
    )


def member(cluster_id: UUID, word: str) -> ClusterMemberRow:
    return ClusterMemberRow(cluster_id=cluster_id, kind=KIND_TERM, word=word, occurrences=1)


def test_selection_jobs_ask_every_cq_of_a_paragraph_with_triples() -> None:
    jobs = selection_jobs(PLAN, [])
    assert [job.cq_id for job in jobs] == [PURPOSE_CQ.cq_id], f"jobs {jobs}"


def test_selection_jobs_list_the_question_answer_and_paragraph_triples() -> None:
    (job,) = selection_jobs(PLAN, [])
    listed = [item.triple_id for item in job.request.triples]
    assert listed == [CONDUCTS.triple_id, ENVISIONS.triple_id], f"triples {listed}"
    assert job.request.question == PURPOSE_CQ.question, f"question {job.request.question}"
    assert job.request.answer == PURPOSE_CQ.answer, f"answer {job.request.answer}"


def test_selection_jobs_skip_a_paragraph_without_triples_or_without_cqs() -> None:
    plan = SelectionPlan(
        document_id=PLAN.document_id,
        round=ROUND_SOURCE,
        cqs=[PURPOSE_CQ],
        triples=[STAFF_ASSISTS],
    )
    jobs = selection_jobs(plan, [])
    assert jobs == [], f"jobs {jobs}"


def test_selection_jobs_skip_stored_cqs() -> None:
    jobs = selection_jobs(PLAN, [selection(PURPOSE_CQ.cq_id, [], [], correct=False)])
    assert jobs == [], f"jobs {jobs}"


def test_support_keeps_the_chosen_triples_a_correct_answer_cited() -> None:
    rows = [
        selection(
            PURPOSE_CQ.cq_id,
            [CONDUCTS.triple_id, ENVISIONS.triple_id],
            [CONDUCTS.triple_id],
            correct=True,
        )
    ]
    expected = [SupportPair(cq_id=PURPOSE_CQ.cq_id, triple_id=CONDUCTS.triple_id)]
    assert support(rows) == expected, f"pairs {support(rows)}"


def test_support_ignores_a_wrong_answer() -> None:
    rows = [selection(PURPOSE_CQ.cq_id, [CONDUCTS.triple_id], [CONDUCTS.triple_id], correct=False)]
    assert support(rows) == [], f"pairs {support(rows)}"


def test_support_ignores_a_cited_triple_that_was_not_chosen() -> None:
    rows = [
        selection(
            PURPOSE_CQ.cq_id,
            [ENVISIONS.triple_id],
            [CONDUCTS.triple_id, ENVISIONS.triple_id],
            correct=True,
        )
    ]
    expected = [SupportPair(cq_id=PURPOSE_CQ.cq_id, triple_id=ENVISIONS.triple_id)]
    assert support(rows) == expected, f"pairs {support(rows)}"


def test_support_counts_a_repeated_row_once() -> None:
    row = selection(PURPOSE_CQ.cq_id, [CONDUCTS.triple_id], [CONDUCTS.triple_id], correct=True)
    assert len(support([row, row])) == 1, f"pairs {support([row, row])}"


def test_group_clusters_collects_members_in_first_appearance_order() -> None:
    first, second = uuid.uuid4(), uuid.uuid4()
    rows = [
        member(first, "Commanders"),
        member(second, "planning"),
        member(first, "commander"),
    ]
    words = []
    for cluster in group_clusters(rows):
        words.append([item.word for item in cluster.members])
    assert words == [["Commanders", "commander"], ["planning"]], f"clusters {words}"


def test_naming_targets_skip_single_members_and_named_clusters() -> None:
    alone, unnamed, named = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    pair = [WordCount(word="Commanders", occurrences=1), WordCount(word="commander", occurrences=1)]
    clusters = [
        StoredCluster(cluster_id=alone, kind=KIND_TERM, members=pair[:1]),
        StoredCluster(cluster_id=unnamed, kind=KIND_TERM, members=pair),
        StoredCluster(cluster_id=named, kind=KIND_TERM, members=pair),
    ]
    names = [ClusterName(cluster_id=named, pref="Commanders", alter=["commander"], hidden=[])]
    assert naming_targets(clusters, names) == [clusters[1]], "targets were not the unnamed pair"


def test_renames_map_alter_and_hidden_to_pref() -> None:
    term_cluster, predicate_cluster = uuid.uuid4(), uuid.uuid4()
    clusters = [
        StoredCluster(cluster_id=term_cluster, kind=KIND_TERM, members=[]),
        StoredCluster(cluster_id=predicate_cluster, kind=KIND_PREDICATE, members=[]),
    ]
    names = [
        ClusterName(
            cluster_id=term_cluster, pref="Commanders", alter=["commander"], hidden=["staff"]
        ),
        ClusterName(cluster_id=predicate_cluster, pref="conduct", alter=["do"], hidden=[]),
    ]
    result = renames(clusters, names)
    expected = {"commander": "Commanders", "staff": "Commanders"}
    assert result.terms == expected, f"terms {result.terms}"
    assert result.predicates == {"do": "conduct"}, f"predicates {result.predicates}"


def test_definition_jobs_make_one_call_per_paragraph_in_paragraph_order() -> None:
    jobs = definition_jobs([PURPOSE_ROW, ROLE_ROW], [STAFF_ASSISTS, CONDUCTS, ENVISIONS])
    assert [job.triple_ids for job in jobs] == [
        [CONDUCTS.triple_id, ENVISIONS.triple_id],
        [STAFF_ASSISTS.triple_id],
    ], f"jobs were {jobs}"


def test_definition_jobs_carry_the_paragraph_and_the_annotation() -> None:
    request = definition_jobs([PURPOSE_ROW, ROLE_ROW], [ANNOTATED_CONDUCTS])[0].request
    assert request.heading_path == PURPOSE_ROW.heading_path, f"heading {request.heading_path}"
    assert request.text == PURPOSE_ROW.text, f"text {request.text}"
    annotation = request.triples[0].annotation
    assert annotation == "planning as a staff activity", f"annotation {annotation!r}"


def test_definition_jobs_skip_a_paragraph_without_pending_triples() -> None:
    jobs = definition_jobs([PURPOSE_ROW, ROLE_ROW], [CONDUCTS])
    assert len(jobs) == len([PURPOSE_ROW]), f"jobs were {jobs}"
    empty = definition_jobs([PURPOSE_ROW, ROLE_ROW], [])
    assert empty == [], f"jobs were {empty}"


def test_definition_jobs_define_be_triples_like_any_other() -> None:
    jobs = definition_jobs([PURPOSE_ROW], [CONDUCTS, CONDUCTS_AS_BE])
    assert len(jobs) == len([PURPOSE_ROW]), f"jobs were {jobs}"
    ids = jobs[0].triple_ids
    assert ids == [CONDUCTS.triple_id, CONDUCTS_AS_BE.triple_id], f"ids {ids}"
    predicates = [triple.predicate for triple in jobs[0].request.triples]
    assert predicates == [CONDUCTS.predicate, "be"], f"predicates {predicates}"


def test_lexicon_jobs_ask_only_paragraphs_holding_a_supported_triple() -> None:
    plan = LexiconPlan(paragraphs=[PURPOSE_ROW, ROLE_ROW], supported=[CONDUCTS], worded=set())
    jobs = lexicon_jobs(plan)
    assert [job.paragraph_id for job in jobs] == [PURPOSE_PARAGRAPH], f"jobs were {jobs}"
    request = jobs[0].request
    assert request.heading_path == PURPOSE_ROW.heading_path, f"heading {request.heading_path}"
    assert request.text == PURPOSE_ROW.text, f"text {request.text}"


def test_lexicon_jobs_skip_a_paragraph_that_has_words() -> None:
    plan = LexiconPlan(
        paragraphs=[PURPOSE_ROW, ROLE_ROW],
        supported=[CONDUCTS, STAFF_ASSISTS],
        worded={PURPOSE_PARAGRAPH},
    )
    jobs = lexicon_jobs(plan)
    assert [job.paragraph_id for job in jobs] == [ROLE_PARAGRAPH], f"jobs were {jobs}"


def test_kind_jobs_make_one_call_per_paragraph_with_its_triples_in_order() -> None:
    jobs = kind_jobs([PURPOSE_ROW, ROLE_ROW], [STAFF_ASSISTS, CONDUCTS, ENVISIONS])
    assert [job.triple_ids for job in jobs] == [
        [CONDUCTS.triple_id, ENVISIONS.triple_id],
        [STAFF_ASSISTS.triple_id],
    ], f"jobs were {jobs}"
    request = jobs[0].request
    assert request.heading_path == PURPOSE_ROW.heading_path, f"heading {request.heading_path}"
    assert request.text == PURPOSE_ROW.text, f"text {request.text}"
    assert request.triples == [CONDUCTS.listed(), ENVISIONS.listed()], f"{request.triples}"


def test_kind_jobs_skip_a_paragraph_without_pending_triples() -> None:
    jobs = kind_jobs([PURPOSE_ROW, ROLE_ROW], [STAFF_ASSISTS])
    assert [job.triple_ids for job in jobs] == [[STAFF_ASSISTS.triple_id]], f"jobs were {jobs}"


COMMANDERS_CLUSTER = uuid.uuid4()
PLANNING_CLUSTER = uuid.uuid4()
CONCEPT_CONDUCTS = uuid.uuid4()


def kind_row(source_kind: TripleKind) -> ConceptKindRow:
    """The concept triple Commanders conduct planning with the kind of one of its sources."""
    return ConceptKindRow(
        concept_triple_id=CONCEPT_CONDUCTS,
        subject="Commanders",
        predicate="conduct",
        object="planning",
        kind=source_kind,
    )


CLASSIFY_PLAN = ClassifyPlan(
    words=[
        ClusterWordRow(cluster_id=COMMANDERS_CLUSTER, word="Commanders", kind="term", head=None),
        ClusterWordRow(cluster_id=COMMANDERS_CLUSTER, word="commander", kind=None, head=None),
        ClusterWordRow(cluster_id=PLANNING_CLUSTER, word="planning", kind="noun", head=None),
    ],
    names=[
        ClusterName(
            cluster_id=COMMANDERS_CLUSTER, pref="Commanders", alter=["commander"], hidden=[]
        )
    ],
    triples=[kind_row("other"), kind_row("intensional")],
)


def test_concept_clusters_give_each_triple_the_strongest_kind_of_its_sources() -> None:
    commanders, planning = concept_clusters(CLASSIFY_PLAN)
    conducts = KindedTriple(
        triple_id=CONCEPT_CONDUCTS,
        subject="Commanders",
        predicate="conduct",
        object="planning",
        kind="intensional",
    )
    assert commanders.triples == [conducts], f"triples were {commanders.triples}"
    assert planning.triples == [conducts], f"triples were {planning.triples}"


def test_concept_clusters_take_the_name_or_the_single_word_as_pref() -> None:
    commanders, planning = concept_clusters(CLASSIFY_PLAN)
    assert (commanders.pref, planning.pref) == ("Commanders", "planning"), "prefs differ"
    expected = [
        ClusterWord(text="Commanders", kind="term", head=None),
        ClusterWord(text="commander", kind=None, head=None),
    ]
    assert commanders.words == expected, f"words were {commanders.words}"

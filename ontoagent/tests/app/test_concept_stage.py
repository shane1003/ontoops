import uuid
from uuid import UUID

import pytest
from app_factory import (
    COMMANDER_CONDUCTS,
    CONDUCT_DEFINITION,
    CONDUCTS,
    ENVISIONS,
    HEADING_PATH,
    PLANNING_VECTORS,
    PURPOSE,
    PURPOSE_CQ,
    PURPOSE_TEXT,
    ROLE,
    ROLE_CQ,
    ROLE_TEXT,
    CqText,
    ParagraphContent,
    document_with_content,
    embedding_services,
    services_with,
)
from fake_models import (
    DRIFTED_CHOICE_OUTPUT,
    WordEmbedder,
    answer_output,
    cluster_kind_key,
    cluster_kind_output,
    definition_key,
    definitions_output,
    keyed_chat,
    kind_key,
    kinds_output,
    lexicon_key,
    members_key,
    name_output,
    question_key,
    supported_answers,
    triples_output,
    verdict_output,
    words_output,
)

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
from app.config import KIND_TERM, ROUND_CONCEPT, ROUND_SOURCE
from app.errors import NotFoundError, StageFailedError, StageOrderError
from app.models import (
    ClusterBatch,
    ClusterKindRow,
    ClusterName,
    ClustersClassified,
    KindsLabeled,
    LexiconBatch,
    NewSelection,
    SelectionRow,
)
from app.services import Services
from app.store import Store
from conceptualizer.config import SLOT_OBJECT, SLOT_SUBJECT
from conceptualizer.lexicon import align_slots, reduce_words
from conceptualizer.models import (
    ListedTriple,
    ListedWord,
    NameChoice,
    SourcedWord,
    WordCluster,
    WordClusters,
    WordCount,
)
from terminologizer.models import Triple

COMMANDERS_PAIR = [
    WordCount(word="Commanders", occurrences=1),
    WordCount(word="commander", occurrences=1),
]
COMMANDER_RENAMED = NameChoice(pref="Commanders", alter=["commander"], hidden=[])
PURPOSE_QUESTION = PURPOSE_CQ.question
ROLE_QUESTION = ROLE_CQ.question
SUPPORTED_CQS = len([PURPOSE_CQ, ROLE_CQ])
SUPPORTED_SOURCE_TRIPLES = len([CONDUCTS, COMMANDER_CONDUCTS])
SOURCE_TERM_CLUSTERS = len([COMMANDERS_PAIR, [WordCount(word="planning", occurrences=2)]])
SOURCE_PREDICATE_CLUSTERS = len([CONDUCTS.predicate])
PURPOSE_DEFINE_KEY = definition_key(HEADING_PATH, PURPOSE_TEXT)
ROLE_DEFINE_KEY = definition_key(HEADING_PATH, ROLE_TEXT)
PURPOSE_LEXICON_KEY = lexicon_key(HEADING_PATH, PURPOSE_TEXT)
ROLE_LEXICON_KEY = lexicon_key(HEADING_PATH, ROLE_TEXT)
PLANNING_WORD = ListedWord(text="planning", kind="term")
PURPOSE_WORDS = [
    ListedWord(text="Commanders", kind="term"),
    PLANNING_WORD,
    ListedWord(text="desired future", kind="other", head="future"),
]
ROLE_WORDS = [
    ListedWord(text="commander", kind="noun"),
    PLANNING_WORD,
    ListedWord(text="staff", kind="noun"),
]
# Commanders and commander share a key whose kind vote ties and goes to term.
LEXICON_KEYS = ["commander", "planning", "desired future", "staff"]
LEXICON_TERMS = ["commander", "planning"]
DELIBERATE_REQUIRES = Triple(
    subject="deliberate attack", predicate="require", object="detailed planning"
)
ATTACK_SEIZES = Triple(subject="attack", predicate="seize", object="objective")
ASSAULT_SEIZES = Triple(subject="assault", predicate="seize", object="objective")
REQUIRE_CQ = CqText(question="What does a deliberate attack require?", answer="Detailed planning.")
SEIZE_CQ = CqText(question="What does an assault seize?", answer="The objective.")
OFFENSE = ParagraphContent(
    text=(
        "A deliberate attack requires detailed planning. An attack or assault seizes the objective."
    ),
    triples=[DELIBERATE_REQUIRES, ATTACK_SEIZES, ASSAULT_SEIZES],
    cqs=[REQUIRE_CQ, SEIZE_CQ],
)
OFFENSE_WORDS = [
    ListedWord(text="deliberate attack", kind="compound", head="attack"),
    ListedWord(text="attack", kind="term"),
    ListedWord(text="objective", kind="noun"),
]
ATTACK_RENAMED = ClusterName(cluster_id=uuid.uuid4(), pref="assault", alter=["attack"], hidden=[])


def source_scripts() -> dict[str, list[str | Exception]]:
    return {
        question_key(PURPOSE_QUESTION): supported_answers("To envision a desired future.", "t1"),
        question_key(ROLE_QUESTION): supported_answers("The commander.", "t1"),
    }


ENVISION_CQ = CqText(question="What do commanders envision?", answer="A desired future.")
FUTURE_CQ = CqText(question="Who envisions a desired future?", answer="Commanders.")
WIDE_PURPOSE = PURPOSE.model_copy(update={"cqs": [PURPOSE_CQ, ENVISION_CQ, FUTURE_CQ]})


def wide_scripts() -> dict[str, list[str | Exception]]:
    """PURPOSE and ROLE are supported; the two added CQs choose nothing."""
    return {
        **source_scripts(),
        question_key(ENVISION_CQ.question): [triples_output()],
        question_key(FUTURE_CQ.question): [triples_output()],
    }


def definition_scripts() -> dict[str, list[str | Exception]]:
    return {
        PURPOSE_DEFINE_KEY: [definitions_output(CONDUCT_DEFINITION)],
        ROLE_DEFINE_KEY: [definitions_output(CONDUCT_DEFINITION)],
    }


def lexicon_scripts() -> dict[str, list[str | Exception]]:
    return {
        PURPOSE_LEXICON_KEY: [words_output(*PURPOSE_WORDS)],
        ROLE_LEXICON_KEY: [words_output(*ROLE_WORDS)],
    }


def planning_lexicon_scripts() -> dict[str, list[str | Exception]]:
    """Word lists naming only planning, so neither commander spelling has an entry."""
    return {
        PURPOSE_LEXICON_KEY: [words_output(PLANNING_WORD)],
        ROLE_LEXICON_KEY: [words_output(PLANNING_WORD)],
    }


def concept_scripts() -> dict[str, list[str | Exception]]:
    return {
        question_key(PURPOSE_QUESTION): supported_answers("To envision a desired future.", "t1"),
        question_key(ROLE_QUESTION): supported_answers("The commander.", "t1"),
    }


def name_scripts() -> dict[str, list[str | Exception]]:
    return {members_key(COMMANDERS_PAIR): [name_output(COMMANDER_RENAMED)]}


def supported(store: Store) -> UUID:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    support_document(document_id, services_with(store, keyed_chat(source_scripts())))
    return document_id


def worded(store: Store) -> UUID:
    document_id = supported(store)
    lexicon_document(document_id, services_with(store, keyed_chat(lexicon_scripts())))
    return document_id


def planning_worded(store: Store) -> UUID:
    document_id = supported(store)
    lexicon_document(document_id, services_with(store, keyed_chat(planning_lexicon_scripts())))
    return document_id


def clustered(store: Store) -> UUID:
    document_id = planning_worded(store)
    services = Services(store, keyed_chat(definition_scripts()), WordEmbedder(PLANNING_VECTORS))
    cluster_document(document_id, services)
    return document_id


def preferred(store: Store) -> UUID:
    document_id = clustered(store)
    prefer_document(document_id, services_with(store, keyed_chat(name_scripts())))
    return document_id


def verified(store: Store) -> UUID:
    document_id = preferred(store)
    verify_document(document_id, services_with(store, keyed_chat(concept_scripts())))
    return document_id


def choose(store: Store, paragraph_id: UUID, choices: list[tuple[str, UUID, list[UUID]]]) -> None:
    """Stores one correct selection per (round, CQ, chosen ids) choice in the paragraph."""
    for round_name, cq_id, chosen_ids in choices:
        store.add_selection(
            NewSelection(
                round=round_name,
                paragraph_id=paragraph_id,
                cq_id=cq_id,
                chosen_ids=chosen_ids,
                answer="stored by hand",
                used_ids=chosen_ids,
                correct=True,
            )
        )


def offense_up_to_verification(store: Store) -> UUID:
    """Takes OFFENSE through concept-verify with attack named into assault.

    Every other subject and object is a cluster of its own. The lexicon, the clusters, the name
    and both selection rounds are stored by hand, and concept-prefer runs on the stored name
    without a model call. Each CQ is answered correctly from the triples that answer it in both
    rounds.
    """
    document_id = document_with_content(store, [OFFENSE])
    products = store.products(document_id)
    paragraph_id = products[0].paragraph_id
    entries = reduce_words(
        [SourcedWord(paragraph_id=paragraph_id, **word.model_dump()) for word in OFFENSE_WORDS]
    )
    slots = align_slots(
        entries, [ListedTriple.model_validate(row.model_dump()) for row in products]
    )
    store.add_lexicon(LexiconBatch(document_id=document_id, entries=entries, slots=slots))
    attack = WordCluster(
        members=[WordCount(word="assault", occurrences=1), WordCount(word="attack", occurrences=1)]
    )
    singles = [
        WordCluster(members=[WordCount(word=word, occurrences=1)])
        for word in ["deliberate attack", "detailed planning", "objective"]
    ]
    store.add_clusters(
        ClusterBatch(
            document_id=document_id,
            terms=WordClusters(clusters=[attack, *singles], gray_pairs=[]),
            predicates=WordClusters(clusters=[], gray_pairs=[]),
        )
    )
    members = store.cluster_members(document_id)
    cluster_id = next(row.cluster_id for row in members if row.word == "attack")
    store.add_name(ATTACK_RENAMED.model_copy(update={"cluster_id": cluster_id}))
    cq_of = {row.question: row.cq_id for row in store.cq_products(document_id)}
    require_cq, seize_cq = cq_of[REQUIRE_CQ.question], cq_of[SEIZE_CQ.question]
    requires, attack_seizes, assault_seizes = (row.triple_id for row in products)
    choose(
        store,
        paragraph_id,
        [
            (ROUND_SOURCE, require_cq, [requires]),
            (ROUND_SOURCE, seize_cq, [attack_seizes, assault_seizes]),
        ],
    )
    prefer_document(document_id, services_with(store, keyed_chat({})))
    concept_of = {row.subject: row.triple_id for row in store.concept_triples(document_id)}
    require_triple = concept_of[DELIBERATE_REQUIRES.subject]
    seize_triple = concept_of[ASSAULT_SEIZES.subject]
    choose(
        store,
        paragraph_id,
        [(ROUND_CONCEPT, require_cq, [require_triple]), (ROUND_CONCEPT, seize_cq, [seize_triple])],
    )
    return document_id


def test_support_document_judges_each_cq_once(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    chat = keyed_chat(source_scripts())
    result = support_document(document_id, services_with(store, chat))
    assert result.calls == SUPPORTED_CQS, f"calls were {result.calls}"
    assert result.cqs == SUPPORTED_CQS, f"cqs were {result.cqs}"
    assert result.triples == SUPPORTED_SOURCE_TRIPLES, f"triples were {result.triples}"
    assert chat.exhausted(), "scripted answers were left unused"
    rows = store.selections(document_id, ROUND_SOURCE)
    assert len(rows) == SUPPORTED_CQS, f"rows were {rows}"


def purpose_ids(store: Store, document_id: UUID) -> tuple[UUID, UUID]:
    """The ids of the CONDUCTS and ENVISIONS product triples."""
    by_statement = {
        (row.subject, row.predicate): row.triple_id for row in store.products(document_id)
    }
    return (
        by_statement[(CONDUCTS.subject, CONDUCTS.predicate)],
        by_statement[(ENVISIONS.subject, ENVISIONS.predicate)],
    )


def purpose_row(store: Store, document_id: UUID) -> SelectionRow:
    cq_id = next(
        row.cq_id for row in store.cq_products(document_id) if row.question == PURPOSE_QUESTION
    )
    return next(row for row in store.selections(document_id, ROUND_SOURCE) if row.cq_id == cq_id)


def test_support_document_stores_the_answer_and_its_cited_triples(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    scripts = source_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [
        triples_output("t1", "t2"),
        answer_output("To envision a desired future.", "t1"),
        verdict_output(correct=True),
    ]
    support_document(document_id, services_with(store, keyed_chat(scripts)))
    conducts, envisions = purpose_ids(store, document_id)
    row = purpose_row(store, document_id)
    assert row.chosen_ids == [conducts, envisions], f"chosen {row.chosen_ids}"
    assert row.used_ids == [conducts], f"used {row.used_ids}"
    assert row.answer == "To envision a desired future.", f"answer {row.answer!r}"
    assert row.correct is True, f"correct {row.correct}"


def test_support_document_keeps_no_support_for_a_wrong_answer(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    scripts = source_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [
        triples_output("t1"),
        answer_output("To plan.", "t1"),
        verdict_output(correct=False),
    ]
    result = support_document(document_id, services_with(store, keyed_chat(scripts)))
    assert (result.cqs, result.triples) == (1, 1), f"result was {result}"
    conducts, _ = purpose_ids(store, document_id)
    row = purpose_row(store, document_id)
    assert row.correct is False, f"correct {row.correct}"
    assert row.used_ids == [conducts], f"used {row.used_ids}"


def test_support_document_skips_answer_and_grade_when_nothing_is_chosen(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    scripts = source_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [triples_output()]
    chat = keyed_chat(scripts)
    support_document(document_id, services_with(store, chat))
    assert len(chat.calls_for(question_key(PURPOSE_QUESTION))) == 1, f"calls {chat.calls}"
    row = purpose_row(store, document_id)
    stored = (row.chosen_ids, row.answer, row.used_ids, row.correct)
    assert stored == ([], None, [], False), f"stored {stored}"


def test_support_document_skips_the_grade_for_an_unanswerable_question(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    scripts = source_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [triples_output("t1"), answer_output(None)]
    chat = keyed_chat(scripts)
    support_document(document_id, services_with(store, chat))
    assert len(chat.calls_for(question_key(PURPOSE_QUESTION))) == len(["select", "answer"]), (
        f"calls {chat.calls}"
    )
    assert chat.exhausted(), "scripted answers were left unused"
    row = purpose_row(store, document_id)
    assert row.answer is None, f"answer {row.answer!r}"
    assert row.correct is False, f"correct {row.correct}"


def test_support_document_rerun_calls_nothing(store: Store) -> None:
    document_id = supported(store)
    chat = keyed_chat({})
    result = support_document(document_id, services_with(store, chat))
    assert result.calls == 0, f"calls were {result.calls}"
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert result.cqs == SUPPORTED_CQS, f"cqs were {result.cqs}"


def test_support_document_stores_an_empty_row_for_a_failed_cq(store: Store) -> None:
    document_id = document_with_content(store, [WIDE_PURPOSE, ROLE])
    scripts = wide_scripts()
    scripts[question_key(PURPOSE_QUESTION)] = [
        triples_output("t1"),
        DRIFTED_CHOICE_OUTPUT,
        DRIFTED_CHOICE_OUTPUT,
    ]
    result = support_document(document_id, services_with(store, keyed_chat(scripts)))
    assert (result.calls, result.failed) == (4, 1), f"result was {result}"
    row = purpose_row(store, document_id)
    stored = (row.chosen_ids, row.answer, row.used_ids, row.correct)
    assert stored == ([], None, [], False), f"stored {stored}"
    chat = keyed_chat({})
    rerun = support_document(document_id, services_with(store, chat))
    assert (rerun.calls, rerun.failed) == (0, 0), f"rerun was {rerun}"
    assert chat.calls == [], f"the model was called: {chat.calls}"
    role_words: dict[str, list[str | Exception]] = {ROLE_LEXICON_KEY: [words_output(*ROLE_WORDS)]}
    finished = lexicon_document(document_id, services_with(store, keyed_chat(role_words)))
    assert finished.failed == 0, f"lexicon was {finished}"


def test_support_document_stores_no_empty_row_when_the_stage_fails(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    drifted: dict[str, list[str | Exception]] = {
        key: [DRIFTED_CHOICE_OUTPUT] * 2 for key in source_scripts()
    }
    with pytest.raises(StageFailedError, match="source support: 2 of 2 units failed"):
        support_document(document_id, services_with(store, keyed_chat(drifted)))
    assert store.selections(document_id, ROUND_SOURCE) == [], "an empty row was stored"
    chat = keyed_chat(source_scripts())
    result = support_document(document_id, services_with(store, chat))
    assert result.calls == SUPPORTED_CQS, f"calls were {result.calls}"


def test_support_document_raises_not_found_without_paragraphs(store: Store) -> None:
    with pytest.raises(NotFoundError, match="has no paragraphs"):
        support_document(uuid.uuid4(), services_with(store, keyed_chat({})))


def test_cluster_document_refuses_before_support_is_complete(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    embedder = WordEmbedder(PLANNING_VECTORS)
    with pytest.raises(StageOrderError, match="run concept-support first"):
        cluster_document(document_id, embedding_services(store, embedder))
    assert embedder.calls == [], f"words were embedded: {embedder.calls}"


def test_cluster_document_refuses_before_the_lexicon(store: Store) -> None:
    document_id = supported(store)
    chat = keyed_chat(definition_scripts())
    embedder = WordEmbedder(PLANNING_VECTORS)
    with pytest.raises(StageOrderError, match="run concept-lexicon first"):
        cluster_document(document_id, Services(store, chat, embedder))
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert embedder.calls == [], f"words were embedded: {embedder.calls}"


def test_cluster_document_counts_aligned_slots_as_their_entry_text(store: Store) -> None:
    document_id = worded(store)
    embedder = WordEmbedder(PLANNING_VECTORS)
    result = cluster_document(
        document_id, Services(store, keyed_chat(definition_scripts()), embedder)
    )
    expected_calls = [["Commanders", "planning"], [CONDUCT_DEFINITION, CONDUCT_DEFINITION]]
    assert embedder.calls == expected_calls, f"embedded {embedder.calls}"
    members = [
        (row.word, row.occurrences)
        for row in store.cluster_members(document_id)
        if row.kind == KIND_TERM
    ]
    expected = [("Commanders", SUPPORTED_SOURCE_TRIPLES), ("planning", SUPPORTED_SOURCE_TRIPLES)]
    assert sorted(members) == expected, f"term members were {members}"
    assert result.terms == len(expected), f"terms were {result.terms}"


def test_cluster_document_clusters_the_words_of_supported_triples(store: Store) -> None:
    document_id = planning_worded(store)
    chat = keyed_chat(definition_scripts())
    embedder = WordEmbedder(PLANNING_VECTORS)
    result = cluster_document(document_id, Services(store, chat, embedder))
    assert result.calls == len(definition_scripts()), f"calls were {result.calls}"
    assert result.terms == SOURCE_TERM_CLUSTERS, f"terms were {result.terms}"
    assert result.predicates == SOURCE_PREDICATE_CLUSTERS, f"predicates were {result.predicates}"
    assert result.gray_pairs == 0, f"gray pairs were {result.gray_pairs}"
    expected = [["Commanders", "commander", "planning"], [CONDUCT_DEFINITION, CONDUCT_DEFINITION]]
    assert embedder.calls == expected, f"embedded {embedder.calls}"
    assert chat.exhausted(), "scripted answers were left unused"


def test_cluster_document_stores_one_definition_per_supported_triple(store: Store) -> None:
    document_id = clustered(store)
    conducting = [
        row.triple_id for row in store.products(document_id) if row.predicate == "conduct"
    ]
    stored = store.definitions(document_id)
    assert [row.triple_id for row in stored] == conducting, f"definitions {stored}"
    assert {row.definition for row in stored} == {CONDUCT_DEFINITION}, f"definitions {stored}"
    assert len(stored) == len([CONDUCTS, COMMANDER_CONDUCTS]), f"definitions {stored}"


def test_cluster_document_sends_the_supported_triples_of_each_paragraph(store: Store) -> None:
    document_id = planning_worded(store)
    chat = keyed_chat(definition_scripts())
    cluster_document(document_id, Services(store, chat, WordEmbedder(PLANNING_VECTORS)))
    humans = [call.human for call in chat.calls_for(PURPOSE_DEFINE_KEY)]
    assert humans == [PURPOSE_DEFINE_KEY + "1. Commanders | conduct | planning"], f"sent {humans}"


def test_cluster_document_rerun_calls_and_embeds_nothing(store: Store) -> None:
    document_id = clustered(store)
    chat = keyed_chat({})
    embedder = WordEmbedder(PLANNING_VECTORS)
    result = cluster_document(document_id, Services(store, chat, embedder))
    assert result.calls == 0, f"calls were {result.calls}"
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert embedder.calls == [], f"words were embedded: {embedder.calls}"
    assert result.terms == SOURCE_TERM_CLUSTERS, f"terms were {result.terms}"


def failed_define_scripts() -> dict[str, list[str | Exception]]:
    return {
        PURPOSE_DEFINE_KEY: [definitions_output(CONDUCT_DEFINITION)],
        ROLE_DEFINE_KEY: [DRIFTED_CHOICE_OUTPUT] * 2,
    }


def test_cluster_document_keeps_other_definitions_after_a_failed_define(store: Store) -> None:
    document_id = planning_worded(store)
    embedder = WordEmbedder(PLANNING_VECTORS)
    services = Services(store, keyed_chat(failed_define_scripts()), embedder)
    with pytest.raises(StageFailedError, match="concept-cluster"):
        cluster_document(document_id, services)
    stored = store.definitions(document_id)
    assert len(stored) == len([CONDUCTS]), f"definitions were {stored}"
    products = store.products(document_id)
    conducts_id = next(row.triple_id for row in products if row.subject == CONDUCTS.subject)
    assert stored[0].triple_id == conducts_id, f"definition belongs to {stored[0].triple_id}"
    assert store.cluster_members(document_id) == [], "clusters were written"
    assert embedder.calls == [], f"words were embedded: {embedder.calls}"


def test_cluster_document_rerun_makes_only_the_failed_define_call(store: Store) -> None:
    document_id = planning_worded(store)
    failing = Services(store, keyed_chat(failed_define_scripts()), WordEmbedder(PLANNING_VECTORS))
    with pytest.raises(StageFailedError, match="concept-cluster"):
        cluster_document(document_id, failing)
    chat = keyed_chat({ROLE_DEFINE_KEY: [definitions_output(CONDUCT_DEFINITION)]})
    result = cluster_document(document_id, Services(store, chat, WordEmbedder(PLANNING_VECTORS)))
    assert result.calls == len([ROLE_DEFINE_KEY]), f"calls were {result.calls}"
    assert chat.exhausted(), "scripted answers were left unused"
    assert result.predicates == SOURCE_PREDICATE_CLUSTERS, f"predicates were {result.predicates}"


def test_prefer_document_refuses_before_clustering(store: Store) -> None:
    document_id = supported(store)
    with pytest.raises(StageOrderError, match="run concept-cluster first"):
        prefer_document(document_id, services_with(store, keyed_chat({})))


def test_prefer_document_names_clusters_and_merges_renamed_triples(store: Store) -> None:
    document_id = clustered(store)
    chat = keyed_chat(name_scripts())
    result = prefer_document(document_id, services_with(store, chat))
    assert result.calls == len(name_scripts()), f"calls were {result.calls}"
    assert result.concept_triples == len([CONDUCTS]), f"concept triples were {result}"
    paragraphs = {row.paragraph_id for row in store.concept_triples(document_id)}
    assert len(paragraphs) == len([PURPOSE, ROLE]), f"paragraphs were {paragraphs}"
    sources = {row.triple_id for row in store.concept_sources(document_id)}
    conducts = {
        row.triple_id for row in store.products(document_id) if row.predicate == CONDUCTS.predicate
    }
    assert sources == conducts, f"sources were {sources}"


def test_prefer_document_merges_triples_the_lexicon_made_identical(store: Store) -> None:
    document_id = worded(store)
    embedder = WordEmbedder(PLANNING_VECTORS)
    cluster_document(document_id, Services(store, keyed_chat(definition_scripts()), embedder))
    chat = keyed_chat({})
    result = prefer_document(document_id, services_with(store, chat))
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert result.concept_triples == len([CONDUCTS]), f"concept triples were {result}"
    stored = {
        (row.subject, row.predicate, row.object) for row in store.concept_triples(document_id)
    }
    expected = {(CONDUCTS.subject, CONDUCTS.predicate, CONDUCTS.object)}
    assert stored == expected, f"concept triples were {stored}"
    sources = {row.triple_id for row in store.concept_sources(document_id)}
    assert len(sources) == SUPPORTED_SOURCE_TRIPLES, f"sources were {sources}"


def test_prefer_document_rerun_calls_nothing(store: Store) -> None:
    document_id = preferred(store)
    chat = keyed_chat({})
    result = prefer_document(document_id, services_with(store, chat))
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert result.concept_triples == len([CONDUCTS]), f"concept triples were {result}"


def test_prefer_document_merges_nothing_after_a_failed_name_choice(store: Store) -> None:
    document_id = clustered(store)
    drifted = keyed_chat({members_key(COMMANDERS_PAIR): [DRIFTED_CHOICE_OUTPUT] * 2})
    with pytest.raises(StageFailedError, match="concept-prefer"):
        prefer_document(document_id, services_with(store, drifted))
    assert store.concept_triples(document_id) == [], "concept triples were written"
    retry = prefer_document(document_id, services_with(store, keyed_chat(name_scripts())))
    assert retry.concept_triples == len([CONDUCTS]), f"concept triples were {retry}"


def test_verify_document_refuses_before_merging(store: Store) -> None:
    document_id = clustered(store)
    with pytest.raises(StageOrderError, match="run concept-prefer first"):
        verify_document(document_id, services_with(store, keyed_chat({})))


def test_verify_document_judges_concept_triples_in_every_source_paragraph(store: Store) -> None:
    document_id = preferred(store)
    chat = keyed_chat(concept_scripts())
    result = verify_document(document_id, services_with(store, chat))
    assert result.calls == len(concept_scripts()), f"calls were {result.calls}"
    assert result.cqs == SUPPORTED_CQS, f"cqs were {result.cqs}"
    assert result.triples == len([CONDUCTS]), f"triples were {result.triples}"
    assert chat.exhausted(), "scripted answers were left unused"


def test_verify_document_keeps_the_source_round(store: Store) -> None:
    document_id = verified(store)
    result = support_document(document_id, services_with(store, keyed_chat({})))
    assert result.triples == SUPPORTED_SOURCE_TRIPLES, f"triples were {result.triples}"


def test_structure_document_refuses_before_verification(store: Store) -> None:
    document_id = preferred(store)
    with pytest.raises(StageOrderError, match="run concept-verify first"):
        structure_document(document_id, services_with(store, keyed_chat({})))


def test_structure_document_groups_terms_by_their_cqs(store: Store) -> None:
    document_id = verified(store)
    result = structure_document(document_id, services_with(store, keyed_chat({})))
    assert result.nodes == 1, f"nodes were {result.nodes}"
    relations = (result.contains, result.shares, result.kind_of)
    assert relations == (0, 0, 0), f"relations were {result}"
    (node,) = store.nodes(document_id)
    assert node.terms == ["Commanders", "planning"], f"terms were {node.terms}"
    assert len(node.cq_ids) == SUPPORTED_CQS, f"cq ids were {node.cq_ids}"


def test_structure_document_rerun_keeps_the_same_nodes(store: Store) -> None:
    document_id = verified(store)
    services = services_with(store, keyed_chat({}))
    first = structure_document(document_id, services)
    second = structure_document(document_id, services)
    assert first == second, f"reruns differ: {first} then {second}"
    assert len(store.nodes(document_id)) == first.nodes, "nodes were added by the rerun"


def test_structure_document_relates_a_kind_compound_to_its_renamed_head(store: Store) -> None:
    document_id = offense_up_to_verification(store)
    result = structure_document(document_id, services_with(store, keyed_chat({})))
    counts = (result.nodes, result.contains, result.shares, result.kind_of)
    assert counts == (len([REQUIRE_CQ, SEIZE_CQ]), 0, 0, 1), f"result was {result}"
    node_of = {node.terms[0]: node.node_id for node in store.nodes(document_id)}
    (relation,) = store.node_relations(document_id)
    pair = (relation.first_node_id, relation.second_node_id)
    assert pair == (node_of["deliberate attack"], node_of["assault"]), f"relation was {relation}"


def test_lexicon_document_refuses_before_support(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    with pytest.raises(StageOrderError, match="run concept-support first"):
        lexicon_document(document_id, services_with(store, keyed_chat({})))


def test_lexicon_document_lists_the_words_of_paragraphs_with_supported_triples(
    store: Store,
) -> None:
    document_id = supported(store)
    chat = keyed_chat(lexicon_scripts())
    result = lexicon_document(document_id, services_with(store, chat))
    assert result.calls == len(lexicon_scripts()), f"calls were {result.calls}"
    assert result.words == len(LEXICON_KEYS), f"words were {result.words}"
    assert result.terms == len(LEXICON_TERMS), f"terms were {result.terms}"
    assert result.aligned_slots == len(store.triple_words(document_id)), f"result {result}"
    slots = len([CONDUCTS, COMMANDER_CONDUCTS]) * len([SLOT_SUBJECT, SLOT_OBJECT])
    assert result.aligned_slots == slots, f"aligned slots were {result.aligned_slots}"
    keys = sorted(row.key for row in store.words(document_id))
    assert keys == sorted(LEXICON_KEYS), f"keys were {keys}"
    assert chat.exhausted(), "scripted answers were left unused"


def test_lexicon_document_rerun_calls_nothing(store: Store) -> None:
    document_id = supported(store)
    first = lexicon_document(document_id, services_with(store, keyed_chat(lexicon_scripts())))
    chat = keyed_chat({})
    second = lexicon_document(document_id, services_with(store, chat))
    assert second.calls == 0, f"calls were {second.calls}"
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert second.model_copy(update={"calls": first.calls}) == first, f"{first} then {second}"


def test_lexicon_document_keeps_other_paragraphs_after_a_failed_call(store: Store) -> None:
    document_id = supported(store)
    scripts = lexicon_scripts()
    scripts[ROLE_LEXICON_KEY] = [DRIFTED_CHOICE_OUTPUT] * 2
    with pytest.raises(StageFailedError, match="concept-lexicon"):
        lexicon_document(document_id, services_with(store, keyed_chat(scripts)))
    purpose_paragraph = store.paragraphs(document_id)[0].paragraph_id
    assert store.worded_paragraph_ids(document_id) == {purpose_paragraph}, "worded paragraphs"
    assert store.words(document_id) == [], "a lexicon was written"
    retry: dict[str, list[str | Exception]] = {ROLE_LEXICON_KEY: [words_output(*ROLE_WORDS)]}
    result = lexicon_document(document_id, services_with(store, keyed_chat(retry)))
    assert result.calls == len(retry), f"calls were {result.calls}"
    assert result.words == len(LEXICON_KEYS), f"words were {result.words}"


def kind_scripts() -> dict[str, list[str | Exception]]:
    return {
        kind_key(HEADING_PATH, PURPOSE_TEXT): [kinds_output("intensional")],
        kind_key(HEADING_PATH, ROLE_TEXT): [kinds_output("extensional")],
    }


def test_kind_document_refuses_before_support(store: Store) -> None:
    document_id = document_with_content(store, [PURPOSE, ROLE])
    chat = keyed_chat({})
    with pytest.raises(StageOrderError, match="run concept-support first"):
        kind_document(document_id, services_with(store, chat))
    assert chat.calls == [], f"the model was called: {chat.calls}"


def test_kind_document_labels_the_supported_triples_of_each_paragraph(store: Store) -> None:
    document_id = supported(store)
    chat = keyed_chat(kind_scripts())
    result = kind_document(document_id, services_with(store, chat))
    expected = KindsLabeled(
        document_id=document_id,
        calls=2,
        failed=0,
        labeled=2,
        intensional=1,
        extensional=1,
        other=0,
    )
    assert result == expected, f"result was {result}"
    purpose_key = kind_key(HEADING_PATH, PURPOSE_TEXT)
    humans = [call.human for call in chat.calls_for(purpose_key)]
    assert humans == [purpose_key + "1. Commanders | conduct | planning"], f"sent {humans}"
    assert chat.exhausted(), "scripted answers were left unused"


def test_kind_document_rerun_calls_nothing(store: Store) -> None:
    document_id = supported(store)
    first = kind_document(document_id, services_with(store, keyed_chat(kind_scripts())))
    chat = keyed_chat({})
    second = kind_document(document_id, services_with(store, chat))
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert second == first.model_copy(update={"calls": 0}), f"{first} then {second}"


def test_kind_document_stores_no_fallback_when_the_stage_fails(store: Store) -> None:
    document_id = supported(store)
    role_key = kind_key(HEADING_PATH, ROLE_TEXT)
    scripts = kind_scripts()
    scripts[role_key] = [kinds_output("extensional", "other")]
    with pytest.raises(StageFailedError, match="concept-kind: 1 of 2 units failed"):
        kind_document(document_id, services_with(store, keyed_chat(scripts)))
    kinds = sorted(row.kind for row in store.triple_kinds(document_id))
    assert kinds == ["intensional"], f"stored kinds were {kinds}"
    chat = keyed_chat({role_key: kind_scripts()[role_key]})
    result = kind_document(document_id, services_with(store, chat))
    assert (result.calls, result.labeled) == (1, 2), f"result was {result}"


OFFENSE_KIND_KEY = kind_key(HEADING_PATH, OFFENSE.text)
# Objective is a noun named only as an object, so it is the one cluster the model decides.
OBJECTIVE_KEY = cluster_kind_key("objective")


def offense_kind_scripts() -> dict[str, list[str | Exception]]:
    """Requires and attack seizes are general; the assault sentence is about one assault."""
    return {OFFENSE_KIND_KEY: [kinds_output("intensional", "intensional", "extensional")]}


def offense_structured(store: Store) -> UUID:
    document_id = offense_up_to_verification(store)
    structure_document(document_id, services_with(store, keyed_chat({})))
    return document_id


def offense_labeled(store: Store) -> UUID:
    document_id = offense_structured(store)
    kind_document(document_id, services_with(store, keyed_chat(offense_kind_scripts())))
    return document_id


def test_classify_document_refuses_before_structure(store: Store) -> None:
    document_id = offense_up_to_verification(store)
    kind_document(document_id, services_with(store, keyed_chat(offense_kind_scripts())))
    with pytest.raises(StageOrderError, match="run concept-structure first"):
        classify_document(document_id, services_with(store, keyed_chat({})))
    assert store.cluster_kinds(document_id) == [], "cluster kinds were written"


def test_classify_document_refuses_before_cluster(store: Store) -> None:
    document_id = supported(store)
    kind_document(document_id, services_with(store, keyed_chat(kind_scripts())))
    with pytest.raises(StageOrderError, match="run concept-structure first"):
        classify_document(document_id, services_with(store, keyed_chat({})))
    assert store.cluster_kinds(document_id) == [], "cluster kinds were written"


def test_classify_document_refuses_before_kinds(store: Store) -> None:
    document_id = offense_structured(store)
    with pytest.raises(StageOrderError, match="run concept-kind first"):
        classify_document(document_id, services_with(store, keyed_chat({})))
    assert store.cluster_kinds(document_id) == [], "cluster kinds were written"


def test_classify_document_decides_by_rule_and_asks_the_model_on_a_conflict(store: Store) -> None:
    document_id = offense_labeled(store)
    chat = keyed_chat({OBJECTIVE_KEY: [cluster_kind_output("class")]})
    result = classify_document(document_id, services_with(store, chat))
    expected = ClustersClassified(
        document_id=document_id,
        calls=1,
        failed=0,
        classes=3,
        individuals=0,
        values=1,
        by_rule={"subject_intensional": 2, "object": 1},
        llm_decided=1,
    )
    assert result == expected, f"result was {result}"
    human = chat.calls[0].human
    sent = (
        "Name: objective\nWords:\n- objective (noun)\nTriples:\n"
        "- assault | seize | objective (intensional)"
    )
    assert human == sent, f"message was {human!r}"
    objective = next(
        row.cluster_id for row in store.cluster_members(document_id) if row.word == "objective"
    )
    stored = [row for row in store.cluster_kinds(document_id) if row.cluster_id == objective]
    llm_row = ClusterKindRow(
        cluster_id=objective, kind="class", decided_by="llm", rule="value_category"
    )
    assert stored == [llm_row], f"objective was stored as {stored}"


def test_classify_document_rerun_calls_nothing(store: Store) -> None:
    document_id = offense_labeled(store)
    first_chat = keyed_chat({OBJECTIVE_KEY: [cluster_kind_output("class")]})
    first = classify_document(document_id, services_with(store, first_chat))
    chat = keyed_chat({})
    second = classify_document(document_id, services_with(store, chat))
    assert chat.calls == [], f"the model was called: {chat.calls}"
    assert second == first.model_copy(update={"calls": 0}), f"{first} then {second}"


def test_classify_document_stores_no_fallback_when_the_stage_fails(store: Store) -> None:
    document_id = offense_labeled(store)
    drifted = keyed_chat({OBJECTIVE_KEY: [DRIFTED_CHOICE_OUTPUT] * 2})
    with pytest.raises(StageFailedError, match="concept-classify: 1 of 1 units failed"):
        classify_document(document_id, services_with(store, drifted))
    decided = sorted(row.decided_by for row in store.cluster_kinds(document_id))
    assert decided == ["rule"] * 3, f"stored rows were {decided}"
    chat = keyed_chat({OBJECTIVE_KEY: [cluster_kind_output("class")]})
    result = classify_document(document_id, services_with(store, chat))
    assert (result.calls, result.llm_decided) == (1, 1), f"result {result}"

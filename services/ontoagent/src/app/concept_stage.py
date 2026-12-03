from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
from app.config import (
    CONCEPT_CONCURRENCY,
    DECIDED_BY_FALLBACK,
    DECIDED_BY_LLM,
    DECIDED_BY_RULE,
    KIND_PREDICATE,
    KIND_TERM,
    ROUND_CONCEPT,
    ROUND_SOURCE,
)
from app.errors import StageOrderError
from app.models import (
    ClassifyPlan,
    ClusterBatch,
    ClusterKindJob,
    ClusterKindRow,
    ClusterName,
    ClustersClassified,
    ConceptTripleBatch,
    CqSelectionJob,
    DefinitionJob,
    KindJob,
    KindsLabeled,
    LexiconBatch,
    LexiconBuilt,
    LexiconJob,
    LexiconPlan,
    NamesChosen,
    NewSelection,
    ParagraphTriple,
    SelectionPlan,
    StoredCluster,
    StructureBatch,
    StructureBuilt,
    SupportJudged,
    TripleDefinition,
    TripleKindRow,
    WordsClustered,
)
from app.services import Services
from app.stage import FanOut, collect, require_paragraphs
from app.store import Store
from conceptualizer.classify import choose_cluster_kind, judge_clusters
from conceptualizer.clustering import cluster_definitions, cluster_words, count_words
from conceptualizer.config import (
    CLUSTER_CLASS,
    CLUSTER_INDIVIDUAL,
    CLUSTER_VALUE,
    RELATION_CONTAINS,
    RELATION_KIND_OF,
    RELATION_SHARES,
    TRIPLE_EXTENSIONAL,
    TRIPLE_INTENSIONAL,
    TRIPLE_OTHER,
    WORD_TERM,
)
from conceptualizer.definitions import define_predicates
from conceptualizer.kinds import label_kinds
from conceptualizer.lexicon import align_slots, apply_lexicon, extract_words, reduce_words
from conceptualizer.merging import merge_triples
from conceptualizer.models import (
    DefinedPredicate,
    TermPair,
    WordCluster,
)
from conceptualizer.naming import choose_name
from conceptualizer.selection import judge_support
from conceptualizer.structure import kind_of_relations, term_structure


def source_triples(document_id: UUID, store: Store) -> list[ParagraphTriple]:
    """Lists the document's product triples in the shape both rounds list triples in."""
    return [ParagraphTriple.model_validate(row.model_dump()) for row in store.products(document_id)]


def source_plan(document_id: UUID, store: Store) -> SelectionPlan:
    """Plans the source round: the document's CQs against its product triples."""
    return SelectionPlan(
        document_id=document_id,
        round=ROUND_SOURCE,
        cqs=store.cq_products(document_id),
        triples=source_triples(document_id, store),
    )


def supported_source(document_id: UUID, store: Store) -> list[ParagraphTriple]:
    """Lists the product triples some CQ supports in the source round, in product order."""
    supported = {pair.triple_id for pair in support(store.selections(document_id, ROUND_SOURCE))}
    return [
        triple for triple in source_triples(document_id, store) if triple.triple_id in supported
    ]


def paragraphs_of(triples: list[ParagraphTriple]) -> set[UUID]:
    """Returns the paragraphs the triples come from, the units of the paragraph-wise stages."""
    return {triple.paragraph_id for triple in triples}


def finished_support(document_id: UUID, store: Store) -> list[ParagraphTriple]:
    """Lists the supported source triples once every CQ of the source round has a stored row.

    Args:
        document_id: The document.
        store: The store holding its selections.

    Returns:
        The supported source triples in product order.

    Raises:
        StageOrderError: when some CQ of the source round has no stored row yet.
    """
    pending = selection_jobs(
        source_plan(document_id, store), store.selections(document_id, ROUND_SOURCE)
    )
    if pending:
        raise StageOrderError(
            f"document {document_id} has unfinished support judgement; run concept-support first"
        )
    return supported_source(document_id, store)


def concept_plan(document_id: UUID, store: Store) -> SelectionPlan:
    """Plans the concept round: the document's CQs against its concept triples.

    Raises:
        StageOrderError: when supported source triples have no concept triples yet.
    """
    concept = store.concept_triples(document_id)
    if not concept and supported_source(document_id, store):
        raise StageOrderError(
            f"document {document_id} has supported triples but no concept triples; "
            "run concept-prefer first"
        )
    return SelectionPlan(
        document_id=document_id,
        round=ROUND_CONCEPT,
        cqs=store.cq_products(document_id),
        triples=concept,
    )


def judge_cq(job: CqSelectionJob, services: Services) -> None:
    """Judges one CQ's support with three model calls and stores the outcome in one transaction."""
    judgement = judge_support(job.request, services.chat)
    services.store.add_selection(
        NewSelection(
            round=job.round,
            paragraph_id=job.paragraph_id,
            cq_id=job.cq_id,
            **judgement.model_dump(),
        )
    )


def judge_round(plan: SelectionPlan, services: Services) -> SupportJudged:
    """Judges every CQ of the round without a stored row and reports the support after it.

    Note:
        Each CQ is one unit that selects, answers and grades in turn and stores one row at the
        end. Every CQ is submitted before any result is read, so one failed CQ leaves the others
        stored. The empty rows of the failed CQs are stored only after the failure ratio passed
        the breaker, so a rerun that the breaker stopped judges every unit again. A stored row,
        empty or not, makes a rerun skip its CQ.
    """
    store = services.store
    stored = store.selections(plan.document_id, plan.round)
    jobs = {job.cq_id: job for job in selection_jobs(plan, stored)}
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {pool.submit(judge_cq, job, services): cq_id for cq_id, job in jobs.items()}
    _, failed = collect(FanOut(f"{plan.round} support", len(jobs) + len(stored)), futures)
    for cq_id in failed:
        job = jobs[cq_id]
        store.add_selection(
            NewSelection(
                round=job.round,
                paragraph_id=job.paragraph_id,
                cq_id=cq_id,
                chosen_ids=[],
                answer=None,
                used_ids=[],
                correct=False,
            )
        )
    pairs = support(store.selections(plan.document_id, plan.round))
    return SupportJudged(
        document_id=plan.document_id,
        calls=len(jobs),
        failed=len(failed),
        cqs=len({pair.cq_id for pair in pairs}),
        triples=len({pair.triple_id for pair in pairs}),
    )


def support_document(document_id: UUID, services: Services) -> SupportJudged:
    """Judges each CQ of the document against its paragraph's product triples."""
    require_paragraphs(document_id, services.store)
    return judge_round(source_plan(document_id, services.store), services)


def extract_paragraph(job: LexiconJob, services: Services) -> None:
    """Lists the words of one paragraph and stores them in one transaction."""
    services.store.add_paragraph_words(job.paragraph_id, extract_words(job.request, services.chat))


def lexicon_document(document_id: UUID, services: Services) -> LexiconBuilt:
    """Lists the words of every paragraph with a supported triple, then builds the lexicon once.

    Args:
        document_id: The document.
        services: The store and the chat model.

    Returns:
        The word list calls this request made and the stored lexicon counts.

    Raises:
        StageOrderError: when some CQ of the source round has no stored row yet.

    Note:
        Every call is submitted before any result is read, so one failed call leaves the other
        paragraphs' words stored. The lexicon is built from the words stored when it does not
        exist yet, so a paragraph that failed then is left out of it even after a rerun.
    """
    store = services.store
    paragraphs = require_paragraphs(document_id, store)
    supported = finished_support(document_id, store)
    plan = LexiconPlan(
        paragraphs=paragraphs, supported=supported, worded=store.worded_paragraph_ids(document_id)
    )
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {
            pool.submit(extract_paragraph, job, services): job.paragraph_id
            for job in lexicon_jobs(plan)
        }
    _, failed = collect(FanOut("concept-lexicon", len(paragraphs_of(supported))), futures)
    if not store.words(document_id):
        entries = reduce_words(store.paragraph_words(document_id))
        slots = align_slots(entries, [triple.listed() for triple in supported])
        store.add_lexicon(LexiconBatch(document_id=document_id, entries=entries, slots=slots))
    words = store.words(document_id)
    return LexiconBuilt(
        document_id=document_id,
        calls=len(futures),
        failed=len(failed),
        words=len(words),
        terms=sum(word.kind == WORD_TERM for word in words),
        aligned_slots=len(store.triple_words(document_id)),
    )


def define_paragraph(job: DefinitionJob, services: Services) -> None:
    """Defines the predicates of one paragraph's triples and stores them in one transaction."""
    texts = define_predicates(job.request, services.chat)
    services.store.add_definitions(
        [
            TripleDefinition(triple_id=triple_id, definition=definition)
            for triple_id, definition in zip(job.triple_ids, texts, strict=True)
        ]
    )


def cluster_document(document_id: UUID, services: Services) -> WordsClustered:
    """Defines the predicates of the supported triples, then clusters their words once.

    Returns:
        The define calls this request made and the stored cluster counts.

    Raises:
        StageOrderError: when some CQ of the source round has no stored row yet, or the lexicon
            is not stored yet.

    Note:
        Subjects and objects are counted as the text of their lexicon entry. Every define call is
        submitted before any result is read, so one failed call leaves the other paragraphs'
        definitions stored. The clusters are built once, an undefined predicate with an empty
        definition, so a definition a rerun adds is not clustered.
    """
    store = services.store
    paragraphs = require_paragraphs(document_id, store)
    supported = finished_support(document_id, store)
    if supported and not store.words(document_id):
        raise StageOrderError(
            f"document {document_id} has supported triples but no lexicon; "
            "run concept-lexicon first"
        )
    defined = {row.triple_id for row in store.definitions(document_id)}
    pending = [triple for triple in supported if triple.triple_id not in defined]
    define_jobs = definition_jobs(paragraphs, pending)
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {
            pool.submit(define_paragraph, job, services): job.triple_ids[0] for job in define_jobs
        }
    _, failed = collect(FanOut("concept-cluster", len(paragraphs_of(supported))), futures)
    if not store.cluster_members(document_id):
        definition_of = {row.triple_id: row.definition for row in store.definitions(document_id)}
        listed = [triple.listed() for triple in supported]
        words = count_words(apply_lexicon(listed, store.triple_words(document_id)))
        predicates = [
            DefinedPredicate(
                predicate=triple.predicate, definition=definition_of.get(triple.triple_id, "")
            )
            for triple in supported
        ]
        store.add_clusters(
            ClusterBatch(
                document_id=document_id,
                terms=cluster_words(words.terms, services.embedder),
                predicates=cluster_definitions(predicates, services.embedder),
            )
        )
    kinds = Counter(cluster.kind for cluster in group_clusters(store.cluster_members(document_id)))
    return WordsClustered(
        document_id=document_id,
        calls=len(futures),
        failed=len(failed),
        terms=kinds[KIND_TERM],
        predicates=kinds[KIND_PREDICATE],
        gray_pairs=len(store.gray_pairs(document_id)),
    )


def name_one(cluster: StoredCluster, services: Services) -> None:
    """Chooses the names of one cluster and stores them in one transaction."""
    choice = choose_name(WordCluster(members=cluster.members), services.chat)
    services.store.add_name(
        ClusterName(
            cluster_id=cluster.cluster_id,
            pref=choice.pref,
            alter=choice.alter,
            hidden=choice.hidden,
        )
    )


def prefer_document(document_id: UUID, services: Services) -> NamesChosen:
    """Names every cluster of two or more words, then rewrites and merges the triples once.

    Raises:
        StageOrderError: when supported triples exist but no word clusters are stored.

    Note:
        Every name choice is submitted before any result is read. The merge runs once, after the
        calls, so a cluster whose call failed keeps its words unrenamed even after a rerun.
    """
    store = services.store
    require_paragraphs(document_id, store)
    supported = supported_source(document_id, store)
    clusters = group_clusters(store.cluster_members(document_id))
    if supported and not clusters:
        raise StageOrderError(
            f"document {document_id} has supported triples but no word clusters; "
            "run concept-cluster first"
        )
    targets = naming_targets(clusters, store.names(document_id))
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {
            pool.submit(name_one, cluster, services): cluster.cluster_id for cluster in targets
        }
    naming = FanOut("concept-prefer", sum(len(cluster.members) > 1 for cluster in clusters))
    _, failed = collect(naming, futures)
    if not store.concept_triples(document_id):
        listed = [triple.listed() for triple in supported]
        merged = merge_triples(
            apply_lexicon(listed, store.triple_words(document_id)),
            renames(clusters, store.names(document_id)),
        )
        store.add_concept_triples(ConceptTripleBatch(document_id=document_id, triples=merged))
    concept = store.concept_triples(document_id)
    return NamesChosen(
        document_id=document_id,
        calls=len(targets),
        failed=len(failed),
        concept_triples=len({triple.triple_id for triple in concept}),
    )


def verify_document(document_id: UUID, services: Services) -> SupportJudged:
    """Judges support again with the concept triples in every paragraph of their sources."""
    require_paragraphs(document_id, services.store)
    return judge_round(concept_plan(document_id, services.store), services)


def structure_document(document_id: UUID, services: Services) -> StructureBuilt:
    """Builds the term nodes and their relations once from the re-verified support.

    Raises:
        StageOrderError: when some CQ of the concept round has no stored row yet.

    Note:
        kind_of relations join the node holding a kind compound entry's text to the node holding
        its head entry's text, each renamed to its cluster's pref; no node is made for them.
    """
    store = services.store
    require_paragraphs(document_id, store)
    plan = concept_plan(document_id, store)
    selections = store.selections(document_id, ROUND_CONCEPT)
    if selection_jobs(plan, selections):
        raise StageOrderError(
            f"document {document_id} has unfinished re-verification; run concept-verify first"
        )
    if not store.nodes(document_id):
        structure = term_structure(
            [triple.listed() for triple in plan.triples], support(selections)
        )
        terms = renames(
            group_clusters(store.cluster_members(document_id)), store.names(document_id)
        ).terms
        pairs = [
            TermPair(
                child=terms.get(pair.child, pair.child), parent=terms.get(pair.parent, pair.parent)
            )
            for pair in store.kind_word_pairs(document_id)
        ]
        structure.relations.extend(kind_of_relations(structure.nodes, pairs))
        store.add_structure(StructureBatch(document_id=document_id, structure=structure))
    relations = [row.relation for row in store.node_relations(document_id)]
    return StructureBuilt(
        document_id=document_id,
        nodes=len(store.nodes(document_id)),
        contains=relations.count(RELATION_CONTAINS),
        shares=relations.count(RELATION_SHARES),
        kind_of=relations.count(RELATION_KIND_OF),
    )


def label_paragraph(job: KindJob, services: Services) -> None:
    """Labels the kinds of one paragraph's triples and stores them in one transaction."""
    kinds = label_kinds(job.request, services.chat)
    services.store.add_triple_kinds(
        [
            TripleKindRow(triple_id=triple_id, kind=kind)
            for triple_id, kind in zip(job.triple_ids, kinds, strict=True)
        ]
    )


def kind_document(document_id: UUID, services: Services) -> KindsLabeled:
    """Labels the kind of knowledge each supported triple states, one call per paragraph.

    Args:
        document_id: The document.
        services: The store and the chat model.

    Returns:
        The label calls this request made and the stored kind counts.

    Raises:
        StageOrderError: when some CQ of the source round has no stored row yet.

    Note:
        Every call is submitted before any result is read, so one failed call leaves the other
        paragraphs' kinds stored and a rerun asks only the paragraphs without them. The fallback
        kinds of the failed calls are stored only after the failure ratio passed the breaker, so a
        rerun that the breaker stopped asks every paragraph again.
    """
    store = services.store
    paragraphs = require_paragraphs(document_id, store)
    supported = finished_support(document_id, store)
    labeled = {row.triple_id for row in store.triple_kinds(document_id)}
    pending = [triple for triple in supported if triple.triple_id not in labeled]
    jobs = {job.triple_ids[0]: job for job in kind_jobs(paragraphs, pending)}
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {pool.submit(label_paragraph, job, services): unit for unit, job in jobs.items()}
    _, failed = collect(FanOut("concept-kind", len(paragraphs_of(supported))), futures)
    for unit in failed:
        store.add_triple_kinds(
            [
                TripleKindRow(triple_id=triple_id, kind="other")
                for triple_id in jobs[unit].triple_ids
            ]
        )
    kinds = Counter(row.kind for row in store.triple_kinds(document_id))
    return KindsLabeled(
        document_id=document_id,
        calls=len(futures),
        failed=len(failed),
        labeled=kinds.total(),
        intensional=kinds[TRIPLE_INTENSIONAL],
        extensional=kinds[TRIPLE_EXTENSIONAL],
        other=kinds[TRIPLE_OTHER],
    )


def choose_kind(job: ClusterKindJob, services: Services) -> None:
    """Asks the kind of one conflicting cluster and stores it in one transaction."""
    kind = choose_cluster_kind(job.cluster, services.chat)
    services.store.add_cluster_kinds(
        [
            ClusterKindRow(
                cluster_id=job.cluster.cluster_id,
                kind=kind,
                decided_by=DECIDED_BY_LLM,
                rule=job.conflict,
            )
        ]
    )


def classify_document(document_id: UUID, services: Services) -> ClustersClassified:
    """Decides whether each term cluster names a class, an individual or a value.

    Args:
        document_id: The document.
        services: The store and the chat model.

    Returns:
        The cluster kind calls this request made and the stored kind counts.

    Raises:
        StageOrderError: when term clusters have no structure yet, or a supported triple has no
            kind.

    Note:
        Rule decisions of clusters without a stored kind are stored in one transaction before any
        call; every call is submitted before any result is read. The fallback kinds of the failed
        calls are stored only after the failure ratio passed the breaker, so a rerun that the
        breaker stopped asks every cluster again.
    """
    store = services.store
    require_paragraphs(document_id, store)
    supported = supported_source(document_id, store)
    if supported and not store.nodes(document_id):
        raise StageOrderError(
            f"document {document_id} has supported triples but no structure; "
            "run concept-structure first"
        )
    labeled = {row.triple_id for row in store.triple_kinds(document_id)}
    if any(triple.triple_id not in labeled for triple in supported):
        raise StageOrderError(
            f"document {document_id} has supported triples without a kind; run concept-kind first"
        )
    plan = ClassifyPlan(
        words=store.cluster_words(document_id),
        names=store.names(document_id),
        triples=store.concept_kinds(document_id),
    )
    clusters = {cluster.cluster_id: cluster for cluster in concept_clusters(plan)}
    stored = {row.cluster_id for row in store.cluster_kinds(document_id)}
    judgements = judge_clusters(list(clusters.values()))
    conflicts = sum(judgement.kind is None for judgement in judgements)
    judged = [judgement for judgement in judgements if judgement.cluster_id not in stored]
    store.add_cluster_kinds(
        [
            ClusterKindRow(
                cluster_id=judgement.cluster_id,
                kind=judgement.kind,
                decided_by=DECIDED_BY_RULE,
                rule=judgement.rule,
            )
            for judgement in judged
            if judgement.kind
        ]
    )
    jobs = {
        judgement.cluster_id: ClusterKindJob(
            cluster=clusters[judgement.cluster_id],
            conflict=judgement.rule,
            fallback=judgement.fallback,
        )
        for judgement in judged
        if judgement.kind is None
    }
    with ThreadPoolExecutor(max_workers=CONCEPT_CONCURRENCY) as pool:
        futures = {pool.submit(choose_kind, job, services): unit for unit, job in jobs.items()}
    _, failed = collect(FanOut("concept-classify", conflicts), futures)
    for unit in failed:
        store.add_cluster_kinds(
            [
                ClusterKindRow(
                    cluster_id=unit,
                    kind=jobs[unit].fallback,
                    decided_by=DECIDED_BY_FALLBACK,
                    rule=jobs[unit].conflict,
                )
            ]
        )
    rows = store.cluster_kinds(document_id)
    kinds = Counter(row.kind for row in rows)
    return ClustersClassified(
        document_id=document_id,
        calls=len(futures),
        failed=len(failed),
        classes=kinds[CLUSTER_CLASS],
        individuals=kinds[CLUSTER_INDIVIDUAL],
        values=kinds[CLUSTER_VALUE],
        by_rule=Counter(row.rule for row in rows if row.decided_by == DECIDED_BY_RULE),
        llm_decided=sum(row.decided_by == DECIDED_BY_LLM for row in rows),
    )

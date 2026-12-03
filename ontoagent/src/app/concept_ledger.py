from collections import defaultdict
from uuid import UUID

from app.config import KIND_TERM
from app.models import (
    ClassifyPlan,
    ClusterMemberRow,
    ClusterName,
    CqSelectionJob,
    DefinitionJob,
    KindJob,
    LexiconJob,
    LexiconPlan,
    ParagraphRow,
    ParagraphTriple,
    SelectionPlan,
    SelectionRow,
    StoredCluster,
)
from conceptualizer.classify import strongest_kind
from conceptualizer.models import (
    AnnotatedTriple,
    ClusterWord,
    ConceptCluster,
    DefinitionRequest,
    KindedTriple,
    KindRequest,
    LexiconRequest,
    Renames,
    SupportPair,
    SupportRequest,
    TripleKind,
    WordCount,
)


def selection_jobs(plan: SelectionPlan, stored: list[SelectionRow]) -> list[CqSelectionJob]:
    """Lists the CQs of the round that have no stored row yet.

    Returns:
        One job per CQ, in the plan's CQ order, each listing its paragraph's triples.

    Note:
        Only paragraphs holding at least one CQ and one triple take part, so a CQ in a paragraph
        without triples is no unit and gets no row.
    """
    done = {(row.paragraph_id, row.cq_id) for row in stored}
    triples_by_paragraph: dict[UUID, list[ParagraphTriple]] = defaultdict(list)
    for triple in plan.triples:
        triples_by_paragraph[triple.paragraph_id].append(triple)
    jobs = []
    for cq in plan.cqs:
        listed = [triple.listed() for triple in triples_by_paragraph[cq.paragraph_id]]
        if not listed or (cq.paragraph_id, cq.cq_id) in done:
            continue
        request = SupportRequest(question=cq.question, answer=cq.answer, triples=listed)
        jobs.append(
            CqSelectionJob(
                round=plan.round, paragraph_id=cq.paragraph_id, cq_id=cq.cq_id, request=request
            )
        )
    return jobs


def definition_jobs(
    paragraphs: list[ParagraphRow], pending: list[ParagraphTriple]
) -> list[DefinitionJob]:
    """Lists one define call per paragraph holding pending triples.

    Returns:
        The jobs in paragraph order.
    """
    triples_by_paragraph: dict[UUID, list[ParagraphTriple]] = defaultdict(list)
    for triple in pending:
        triples_by_paragraph[triple.paragraph_id].append(triple)
    jobs = []
    for paragraph in paragraphs:
        triples = triples_by_paragraph[paragraph.paragraph_id]
        if not triples:
            continue
        request = DefinitionRequest(
            heading_path=paragraph.heading_path,
            text=paragraph.text,
            triples=[AnnotatedTriple.model_validate(triple.model_dump()) for triple in triples],
        )
        jobs.append(
            DefinitionJob(triple_ids=[triple.triple_id for triple in triples], request=request)
        )
    return jobs


def lexicon_jobs(plan: LexiconPlan) -> list[LexiconJob]:
    """Lists one word list call per paragraph that holds a supported triple and has no words yet.

    Args:
        plan: The document's paragraphs, supported source triples and already listed paragraphs.

    Returns:
        The jobs in paragraph order.
    """
    wanted = {triple.paragraph_id for triple in plan.supported} - plan.worded
    return [
        LexiconJob(
            paragraph_id=paragraph.paragraph_id,
            request=LexiconRequest(heading_path=paragraph.heading_path, text=paragraph.text),
        )
        for paragraph in plan.paragraphs
        if paragraph.paragraph_id in wanted
    ]


def support(selections: list[SelectionRow]) -> list[SupportPair]:
    """Pairs a CQ with each triple it chose and its answer cited, when that answer was correct.

    Returns:
        Distinct pairs in row order, then in each row's chosen order.
    """
    pairs: dict[SupportPair, None] = {}
    for row in selections:
        if not row.correct:
            continue
        used = set(row.used_ids)
        pairs.update(
            dict.fromkeys(
                SupportPair(cq_id=row.cq_id, triple_id=triple_id)
                for triple_id in row.chosen_ids
                if triple_id in used
            )
        )
    return list(pairs)


def group_clusters(rows: list[ClusterMemberRow]) -> list[StoredCluster]:
    """Collects member rows into clusters, in the order each cluster first appears."""
    clusters: dict[UUID, StoredCluster] = {}
    for row in rows:
        cluster = clusters.setdefault(
            row.cluster_id, StoredCluster(cluster_id=row.cluster_id, kind=row.kind, members=[])
        )
        cluster.members.append(WordCount(word=row.word, occurrences=row.occurrences))
    return list(clusters.values())


def naming_targets(clusters: list[StoredCluster], names: list[ClusterName]) -> list[StoredCluster]:
    """Lists the clusters of two or more members that have no stored name yet."""
    named = {name.cluster_id for name in names}
    return [
        cluster
        for cluster in clusters
        if len(cluster.members) > 1 and cluster.cluster_id not in named
    ]


def renames(clusters: list[StoredCluster], names: list[ClusterName]) -> Renames:
    """Maps every alter and hidden word to its cluster's pref, terms and predicates apart."""
    kind_of = {cluster.cluster_id: cluster.kind for cluster in clusters}
    result = Renames(terms={}, predicates={})
    for name in names:
        target = result.terms if kind_of[name.cluster_id] == KIND_TERM else result.predicates
        for word in name.alter + name.hidden:
            target[word] = name.pref
    return result


def kind_jobs(paragraphs: list[ParagraphRow], pending: list[ParagraphTriple]) -> list[KindJob]:
    """Lists one label call per paragraph holding unlabeled supported triples.

    Returns:
        The jobs in paragraph order.
    """
    triples_by_paragraph: dict[UUID, list[ParagraphTriple]] = defaultdict(list)
    for triple in pending:
        triples_by_paragraph[triple.paragraph_id].append(triple)
    jobs = []
    for paragraph in paragraphs:
        triples = triples_by_paragraph[paragraph.paragraph_id]
        if not triples:
            continue
        request = KindRequest(
            heading_path=paragraph.heading_path,
            text=paragraph.text,
            triples=[triple.listed() for triple in triples],
        )
        jobs.append(KindJob(triple_ids=[triple.triple_id for triple in triples], request=request))
    return jobs


def concept_clusters(plan: ClassifyPlan) -> list[ConceptCluster]:
    """Gathers each term cluster's words and the concept triples that name it.

    Returns:
        One cluster per term cluster in the order of its words, each triple once with the
        strongest kind of its sources.

    Note:
        After concept-prefer every member of a cluster reads as its pref in the concept triples,
        so a triple names the cluster when its subject or object is the pref. A cluster of one
        word has no name row and its word is the pref.
    """
    kinds_of: dict[UUID, list[TripleKind]] = defaultdict(list)
    row_of = {}
    for row in plan.triples:
        kinds_of[row.concept_triple_id].append(row.kind)
        row_of[row.concept_triple_id] = row
    triples_of: dict[str, list[KindedTriple]] = defaultdict(list)
    for triple_id, row in row_of.items():
        triple = KindedTriple(
            triple_id=triple_id,
            subject=row.subject,
            predicate=row.predicate,
            object=row.object,
            kind=strongest_kind(kinds_of[triple_id]),
        )
        triples_of[row.subject].append(triple)
        if row.object != row.subject:
            triples_of[row.object].append(triple)
    words_of: dict[UUID, list[ClusterWord]] = defaultdict(list)
    for row in plan.words:
        words_of[row.cluster_id].append(ClusterWord(text=row.word, kind=row.kind, head=row.head))
    pref_of = {name.cluster_id: name.pref for name in plan.names}
    clusters = []
    for cluster_id, words in words_of.items():
        pref = pref_of.get(cluster_id, words[0].text)
        clusters.append(
            ConceptCluster(cluster_id=cluster_id, pref=pref, words=words, triples=triples_of[pref])
        )
    return clusters

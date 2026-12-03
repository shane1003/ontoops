from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from conceptualizer.config import (
    CHOICE_MAX_TOKENS,
    CLUSTER_CLASS,
    CLUSTER_INDIVIDUAL,
    CLUSTER_VALUE,
    PROMPTS,
    TRIPLE_EXTENSIONAL,
    TRIPLE_INTENSIONAL,
    TRIPLE_KIND_ORDER,
    TRIPLE_OTHER,
    WORD_COMPOUND,
    WORD_NOUN,
    WORD_OTHER,
    WORD_TERM,
)
from conceptualizer.errors import ClusterKindLLMError
from conceptualizer.models import (
    ClusterJudgement,
    ClusterKind,
    ClusterKindChoice,
    ConceptCluster,
    TripleKind,
)
from llm.fuse import FusedCall, fused


def strongest_kind(kinds: list[TripleKind]) -> TripleKind:
    """Returns the strongest of the kinds, intensional over extensional over other.

    Args:
        kinds: The kinds of one concept triple's sources; never empty.

    Returns:
        The first kind of TRIPLE_KIND_ORDER that the list holds.
    """
    return next(kind for kind in TRIPLE_KIND_ORDER if kind in kinds)


def judge_cluster(cluster: ConceptCluster, classes: set[str]) -> ClusterJudgement:
    """Decides a cluster's kind by the first rule that fires, unless a conflict sends it on.

    Args:
        cluster: The cluster with its words and the concept triples that name it by its pref.
        classes: The words of the clusters a rule decided class without a conflict.

    Returns:
        The kind and the rule that fired, or no kind and the first conflict found; either way the
        fired rule's kind as the fallback.

    Note:
        Rules: subject of an intensional triple is class (subject_intensional); subject of any
        triple is individual (subject); object only with every triple other is value
        (object_other); object only with a compound word whose head is in classes is individual
        (compound_head_class); anything else is value (object). Conflicts: subject of both
        intensional and extensional triples (subject_mixed); rule subject with a term, compound
        or noun word (individual_category); a class whose every lexicon word is other
        (class_other); rule object with a term, compound or noun word (value_category).
        compound_head_class reads the word kinds itself, so no word kind conflict applies to it.
    """
    subjects = {triple.kind for triple in cluster.triples if triple.subject == cluster.pref}
    objects = {triple.kind for triple in cluster.triples if triple.object == cluster.pref}
    word_kinds = {word.kind for word in cluster.words if word.kind}
    category = bool(word_kinds & {WORD_TERM, WORD_COMPOUND, WORD_NOUN})
    head_class = any(word.kind == WORD_COMPOUND and word.head in classes for word in cluster.words)
    rules: list[tuple[ClusterKind, str, bool]] = [
        (CLUSTER_CLASS, "subject_intensional", TRIPLE_INTENSIONAL in subjects),
        (CLUSTER_INDIVIDUAL, "subject", bool(subjects)),
        (CLUSTER_VALUE, "object_other", objects <= {TRIPLE_OTHER}),
        (CLUSTER_INDIVIDUAL, "compound_head_class", head_class),
        (CLUSTER_VALUE, "object", True),
    ]
    kind, rule, _ = next(entry for entry in rules if entry[2])
    conflicts = [
        ("subject_mixed", {TRIPLE_INTENSIONAL, TRIPLE_EXTENSIONAL} <= subjects),
        ("individual_category", rule == "subject" and category),
        ("class_other", kind == CLUSTER_CLASS and word_kinds == {WORD_OTHER}),
        ("value_category", rule == "object" and category),
    ]
    conflict = next((name for name, found in conflicts if found), None)
    if conflict:
        return ClusterJudgement(
            cluster_id=cluster.cluster_id, kind=None, rule=conflict, fallback=kind
        )
    return ClusterJudgement(cluster_id=cluster.cluster_id, kind=kind, rule=rule, fallback=kind)


def judge_clusters(clusters: list[ConceptCluster]) -> list[ClusterJudgement]:
    """Judges every cluster after finding the class clusters compound_head_class reads.

    Returns:
        One judgement per cluster, in the given order.

    Note:
        The first pass judges with no classes, which only rule compound_head_class can notice;
        the words of the clusters it decides class make the classes of the second pass. A class
        decided by the cluster kind call is not among them.
    """
    classes: set[str] = set()
    for cluster in clusters:
        if judge_cluster(cluster, set()).kind == CLUSTER_CLASS:
            classes.update(word.text for word in cluster.words)
    return [judge_cluster(cluster, classes) for cluster in clusters]


def choose_cluster_kind(cluster: ConceptCluster, chat: BaseChatModel) -> ClusterKind:
    """Asks whether a conflicting cluster names a class, an individual or a value.

    Args:
        cluster: The cluster with its words and the concept triples that name it.
        chat: The chat model asked once.

    Returns:
        The kind the model chose.

    Raises:
        ClusterKindLLMError: when the model output does not parse.

    Note:
        The message shows the pref, each word with its lexicon kind when it has one, and the first
        eight triples by strongest kind and then id, each with its kind. The error message is
        fixed, so model output never appears in it.
    """
    name = "choose_cluster_kind"
    # Enough to show how the document uses the name; a common name has hundreds of triples.
    shown = 8
    words = "\n".join(
        f"- {word.text} ({word.kind})" if word.kind else f"- {word.text}" for word in cluster.words
    )
    ranked = sorted(
        cluster.triples,
        key=lambda triple: (TRIPLE_KIND_ORDER.index(triple.kind), str(triple.triple_id)),
    )
    triples = "\n".join(
        f"- {triple.subject} | {triple.predicate} | {triple.object} ({triple.kind})"
        for triple in ranked[:shown]
    )
    user = f"Name: {cluster.pref}\nWords:\n{words}\nTriples:\n{triples}"
    call = FusedCall(
        name=name,
        system=PROMPTS.system(name),
        user=user,
        schema=ClusterKindChoice,
        max_tokens=CHOICE_MAX_TOKENS,
    )
    try:
        return fused(chat, call).kind
    except OutputParserException as error:
        raise ClusterKindLLMError(f"{name} returned no parseable object") from error

import uuid
from uuid import UUID

import pytest
from fake_models import cluster_kind_key, cluster_kind_output, keyed_chat
from langchain_core.exceptions import OutputParserException

from conceptualizer.classify import (
    choose_cluster_kind,
    judge_cluster,
    judge_clusters,
    strongest_kind,
)
from conceptualizer.config import PROMPTS
from conceptualizer.errors import ClusterKindLLMError
from conceptualizer.models import (
    ClusterJudgement,
    ClusterWord,
    ConceptCluster,
    KindedTriple,
    TripleKind,
)

MAX_TOKENS = 1000
SHOWN = 8
ATTACK_ID = uuid.uuid4()
ATTACK_TERM = ClusterWord(text="attack", kind="term", head=None)
ATTACK_NOUN = ClusterWord(text="attack", kind="noun", head=None)
ATTACK_OTHER = ClusterWord(text="attack", kind="other", head=None)
ATTACK_NO_ENTRY = ClusterWord(text="attack", kind=None, head=None)
DELIBERATE_ATTACK = ClusterWord(text="deliberate attack", kind="compound", head="attack")


def triple(subject: str, object_: str, kind: TripleKind) -> KindedTriple:
    return KindedTriple(
        triple_id=uuid.uuid4(), subject=subject, predicate="seize", object=object_, kind=kind
    )


def cluster(words: list[ClusterWord], triples: list[KindedTriple]) -> ConceptCluster:
    """A cluster whose pref is its first word's text."""
    return ConceptCluster(cluster_id=ATTACK_ID, pref=words[0].text, words=words, triples=triples)


@pytest.mark.parametrize(
    ("kinds", "strongest"),
    [
        (["other", "intensional"], "intensional"),
        (["extensional", "other"], "extensional"),
        (["extensional", "intensional"], "intensional"),
        (["other"], "other"),
    ],
)
def test_strongest_kind_prefers_intensional_then_extensional(
    kinds: list[TripleKind], strongest: TripleKind
) -> None:
    assert strongest_kind(kinds) == strongest, f"{kinds} gave {strongest_kind(kinds)}"


@pytest.mark.parametrize(
    ("judged", "classes", "expected"),
    [
        (
            cluster([ATTACK_TERM], [triple("attack", "objective", "intensional")]),
            set(),
            ("class", "subject_intensional"),
        ),
        (
            cluster([ATTACK_NO_ENTRY], [triple("attack", "objective", "extensional")]),
            set(),
            ("individual", "subject"),
        ),
        (
            cluster([ATTACK_OTHER], [triple("objective", "attack", "other")]),
            set(),
            ("value", "object_other"),
        ),
        (
            cluster([ATTACK_NOUN], [triple("objective", "attack", "other")]),
            set(),
            ("value", "object_other"),
        ),
        (
            cluster([DELIBERATE_ATTACK], [triple("commander", "deliberate attack", "intensional")]),
            {"attack"},
            ("individual", "compound_head_class"),
        ),
        (
            cluster([ATTACK_OTHER], [triple("objective", "attack", "intensional")]),
            set(),
            ("value", "object"),
        ),
        (
            cluster(
                [ATTACK_TERM],
                [
                    triple("attack", "objective", "intensional"),
                    triple("attack", "town", "extensional"),
                ],
            ),
            set(),
            (None, "subject_mixed"),
        ),
        (
            cluster([ATTACK_NOUN], [triple("attack", "objective", "extensional")]),
            set(),
            (None, "individual_category"),
        ),
        (
            cluster([ATTACK_OTHER], [triple("attack", "objective", "intensional")]),
            set(),
            (None, "class_other"),
        ),
        (
            cluster([ATTACK_NO_ENTRY], [triple("attack", "objective", "intensional")]),
            set(),
            ("class", "subject_intensional"),
        ),
        (
            cluster([ATTACK_NOUN], [triple("objective", "attack", "intensional")]),
            set(),
            (None, "value_category"),
        ),
        (
            cluster([DELIBERATE_ATTACK], [triple("commander", "deliberate attack", "intensional")]),
            set(),
            (None, "value_category"),
        ),
    ],
)
def test_judge_cluster_takes_the_first_rule_unless_a_conflict_holds(
    judged: ConceptCluster, classes: set[str], expected: tuple[str | None, str]
) -> None:
    judgement = judge_cluster(judged, classes)
    assert (judgement.kind, judgement.rule) == expected, f"judgement was {judgement}"


def head_and_compound(head_kind: TripleKind) -> list[ConceptCluster]:
    """A compound cluster named only as an object, listed before the cluster of its head."""
    compound = cluster(
        [DELIBERATE_ATTACK], [triple("commander", "deliberate attack", "intensional")]
    )
    head = ConceptCluster(
        cluster_id=uuid.uuid4(),
        pref="attack",
        words=[ATTACK_TERM],
        triples=[triple("attack", "objective", head_kind)],
    )
    return [compound, head]


def test_judge_clusters_reads_a_head_class_decided_later_in_the_list() -> None:
    clusters = head_and_compound("intensional")
    judgements = judge_clusters(clusters)
    expected = [
        ClusterJudgement(
            cluster_id=ATTACK_ID,
            kind="individual",
            rule="compound_head_class",
            fallback="individual",
        ),
        ClusterJudgement(
            cluster_id=clusters[1].cluster_id,
            kind="class",
            rule="subject_intensional",
            fallback="class",
        ),
    ]
    assert judgements == expected, f"judgements were {judgements}"


def test_judge_clusters_leaves_a_compound_whose_head_is_no_class_to_the_model() -> None:
    clusters = head_and_compound("extensional")
    judgements = judge_clusters(clusters)
    rules = [(judgement.kind, judgement.rule, judgement.fallback) for judgement in judgements]
    expected = [(None, "value_category", "value"), (None, "individual_category", "individual")]
    assert rules == expected, f"rules {rules}"


def numbered_triple(number: int, kind: TripleKind) -> KindedTriple:
    return KindedTriple(
        triple_id=UUID(int=number),
        subject="attack",
        predicate="seize",
        object=f"objective {number}",
        kind=kind,
    )


def test_choose_cluster_kind_sends_the_name_words_and_kinded_triples() -> None:
    words = [ATTACK_TERM, ClusterWord(text="attacks", kind=None, head=None)]
    asked = ConceptCluster(
        cluster_id=ATTACK_ID,
        pref="attack",
        words=words,
        triples=[numbered_triple(2, "other"), numbered_triple(1, "extensional")],
    )
    chat = keyed_chat({cluster_kind_key("attack"): [cluster_kind_output("class")]})
    choose_cluster_kind(asked, chat)
    expected = (
        "Name: attack\nWords:\n- attack (term)\n- attacks\nTriples:\n"
        "- attack | seize | objective 1 (extensional)\n"
        "- attack | seize | objective 2 (other)"
    )
    call = chat.calls[0]
    assert call.human == expected, f"message was {call.human!r}"
    assert call.system == PROMPTS.system("choose_cluster_kind"), "system prompt differs"
    assert call.max_tokens == MAX_TOKENS, f"max_tokens was {call.max_tokens}"


def test_choose_cluster_kind_shows_the_eight_strongest_triples() -> None:
    triples = [numbered_triple(number, "other") for number in range(1, SHOWN + 1)]
    triples.append(numbered_triple(SHOWN + 1, "intensional"))
    asked = ConceptCluster(
        cluster_id=ATTACK_ID, pref="attack", words=[ATTACK_TERM], triples=triples
    )
    chat = keyed_chat({cluster_kind_key("attack"): [cluster_kind_output("class")]})
    choose_cluster_kind(asked, chat)
    shown = chat.calls[0].human.split("Triples:\n")[1].splitlines()
    expected = [
        f"- attack | seize | objective {SHOWN + 1} (intensional)",
        *(f"- attack | seize | objective {number} (other)" for number in range(1, SHOWN)),
    ]
    assert shown == expected, f"triples shown were {shown}"


def test_choose_cluster_kind_returns_the_kind() -> None:
    asked = cluster([ATTACK_TERM], [triple("attack", "objective", "intensional")])
    chat = keyed_chat({cluster_kind_key("attack"): [cluster_kind_output("individual")]})
    kind = choose_cluster_kind(asked, chat)
    assert kind == "individual", f"kind was {kind}"


def test_choose_cluster_kind_wraps_an_unknown_kind_without_leaking_it() -> None:
    asked = cluster([ATTACK_TERM], [triple("attack", "objective", "intensional")])
    chat = keyed_chat({cluster_kind_key("attack"): ['{"kind": "property"}'] * 2})
    with pytest.raises(ClusterKindLLMError) as raised:
        choose_cluster_kind(asked, chat)
    assert str(raised.value) == "choose_cluster_kind returned no parseable object", (
        f"message was {raised.value}"
    )
    assert "property" not in str(raised.value), "the model output leaked"
    cause = raised.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause {cause!r}"

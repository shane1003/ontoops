import pytest
from fake_models import DRIFTED_CHOICE_OUTPUT, keyed_chat, members_key, name_output
from langchain_core.exceptions import OutputParserException

from conceptualizer.config import CHOICE_MAX_TOKENS, PROMPTS
from conceptualizer.errors import NameChoiceLLMError
from conceptualizer.models import NameChoice, WordCluster, WordCount
from conceptualizer.naming import CHOOSE_NAME, NAME_FAILURE, choose_name

TIE_COUNT = 3
COMMANDERS = WordCount(word="Commanders", occurrences=TIE_COUNT)
COMMANDER = WordCount(word="commander", occurrences=1)
COMMANDING_OFFICER = WordCount(word="commanding officer", occurrences=1)
STAFF = WordCount(word="staff", occurrences=TIE_COUNT)
CLUSTER = WordCluster(members=[COMMANDERS, COMMANDER, COMMANDING_OFFICER])
KEY = members_key(CLUSTER.members)


def answered(choice: NameChoice) -> NameChoice:
    return choose_name(CLUSTER, keyed_chat({KEY: [name_output(choice)]}))


def test_choose_name_keeps_a_consistent_answer() -> None:
    choice = NameChoice(pref="Commanders", alter=["commander"], hidden=["commanding officer"])
    assert answered(choice) == choice, f"answer changed to {answered(choice)}"


def test_choose_name_sends_members_with_their_counts() -> None:
    chat = keyed_chat({KEY: [name_output(NameChoice(pref="Commanders", alter=[], hidden=[]))]})
    choose_name(CLUSTER, chat)
    (call,) = chat.calls
    expected = "Members:\n- Commanders (x3)\n- commander (x1)\n- commanding officer (x1)"
    assert call.human == expected, f"sent {call.human!r}"
    assert call.system == PROMPTS.system(CHOOSE_NAME), f"system prompt {call.system!r}"
    assert call.max_tokens == CHOICE_MAX_TOKENS, f"max_tokens {call.max_tokens}"


def test_choose_name_falls_back_to_the_most_frequent_member() -> None:
    result = answered(NameChoice(pref="commanders", alter=[], hidden=[]))
    assert result.pref == "Commanders", f"pref {result.pref}"


def test_choose_name_breaks_a_frequency_tie_by_word_order() -> None:
    cluster = WordCluster(members=[STAFF, COMMANDERS])
    chat = keyed_chat(
        {
            members_key([COMMANDERS, STAFF]): [
                name_output(NameChoice(pref="officer", alter=[], hidden=[]))
            ]
        }
    )
    result = choose_name(cluster, chat)
    assert result.pref == "Commanders", f"pref {result.pref}"


def test_choose_name_lists_members_in_one_order_whatever_the_cluster_order() -> None:
    reversed_cluster = WordCluster(members=list(reversed(CLUSTER.members)))
    chat = keyed_chat({KEY: [name_output(NameChoice(pref="Commanders", alter=[], hidden=[]))]})
    choose_name(reversed_cluster, chat)
    (call,) = chat.calls
    assert call.human == KEY, f"sent {call.human!r}"


def test_choose_name_counts_a_missing_member_as_alter() -> None:
    result = answered(NameChoice(pref="Commanders", alter=[], hidden=[]))
    assert result.alter == ["commander", "commanding officer"], f"alter {result.alter}"
    assert result.hidden == [], f"hidden {result.hidden}"


def test_choose_name_counts_a_member_in_both_lists_as_alter() -> None:
    result = answered(NameChoice(pref="Commanders", alter=["commander"], hidden=["commander"]))
    assert "commander" in result.alter, f"alter {result.alter}"
    assert "commander" not in result.hidden, f"hidden {result.hidden}"


def test_choose_name_never_lists_the_pref_again() -> None:
    result = answered(NameChoice(pref="Commanders", alter=["Commanders"], hidden=["Commanders"]))
    assert "Commanders" not in result.alter, f"alter {result.alter}"
    assert "Commanders" not in result.hidden, f"hidden {result.hidden}"


def test_choose_name_wraps_key_drift_without_leaking_it() -> None:
    chat = keyed_chat({KEY: [DRIFTED_CHOICE_OUTPUT, DRIFTED_CHOICE_OUTPUT]})
    with pytest.raises(NameChoiceLLMError) as raised:
        choose_name(CLUSTER, chat)
    assert str(raised.value) == NAME_FAILURE, f"message {raised.value}"
    assert isinstance(raised.value.__cause__, OutputParserException), (
        f"cause {raised.value.__cause__!r}"
    )

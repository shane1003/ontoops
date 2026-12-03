import uuid

import httpx2
import openai
import pytest
from fake_models import (
    DRIFTED_CHOICE_OUTPUT,
    answer_output,
    keyed_chat,
    question_key,
    triples_output,
    verdict_output,
)
from langchain_core.exceptions import OutputParserException

from conceptualizer.config import PROMPTS
from conceptualizer.errors import SelectionLLMError
from conceptualizer.models import (
    AnsweredQuestion,
    JudgeRequest,
    ListedTriple,
    QuestionTriples,
    SupportJudgement,
    SupportRequest,
)
from conceptualizer.selection import answer_question, judge_answer, judge_support, select_triples

CONDUCTS = ListedTriple(
    triple_id=uuid.uuid4(), subject="Commanders", predicate="conduct", object="planning"
)
ENVISIONS = ListedTriple(
    triple_id=uuid.uuid4(), subject="Commanders", predicate="envision", object="desired future"
)
QUESTION_TEXT = "Why do commanders conduct planning?"
GOLD = "To envision a desired future."
QUESTION = QuestionTriples(question=QUESTION_TEXT, triples=[CONDUCTS, ENVISIONS])
REQUEST = SupportRequest(question=QUESTION_TEXT, answer=GOLD, triples=[CONDUCTS, ENVISIONS])
KEY = question_key(QUESTION_TEXT)
LLM_URL = "http://litellm.test/v1/chat/completions"
SELECT_TOKENS = 1000
ANSWER_TOKENS = 1000
JUDGE_TOKENS = 100
CALLS_OF_A_FULL_JUDGEMENT = ["select", "answer", "judge"]
DRIFT_TWICE: list[str | Exception] = [DRIFTED_CHOICE_OUTPUT, DRIFTED_CHOICE_OUTPUT]


def test_select_triples_returns_chosen_ids_in_list_order() -> None:
    chat = keyed_chat({KEY: [triples_output("t2", "t1")]})
    chosen = select_triples(QUESTION, chat)
    assert chosen == [CONDUCTS.triple_id, ENVISIONS.triple_id], f"chosen {chosen}"


def test_select_triples_drops_unlisted_and_repeated_labels() -> None:
    chat = keyed_chat({KEY: [triples_output("t9", "t1", "t1", "Commanders")]})
    chosen = select_triples(QUESTION, chat)
    assert chosen == [CONDUCTS.triple_id], f"chosen {chosen}"


def test_select_triples_may_choose_nothing() -> None:
    chat = keyed_chat({KEY: [triples_output()]})
    chosen = select_triples(QUESTION, chat)
    assert chosen == [], f"chosen {chosen}"


def test_select_triples_sends_the_question_and_labeled_triples_without_the_answer() -> None:
    chat = keyed_chat({KEY: [triples_output("t1")]})
    select_triples(QUESTION, chat)
    expected = (
        "Question: Why do commanders conduct planning?\n\n"
        "Triples:\n"
        "t1: (Commanders | conduct | planning)\n"
        "t2: (Commanders | envision | desired future)"
    )
    assert [call.human for call in chat.calls] == [expected], f"sent {chat.calls}"


def test_select_triples_sends_the_pinned_prompt_and_token_limit() -> None:
    chat = keyed_chat({KEY: [triples_output("t1")]})
    select_triples(QUESTION, chat)
    (call,) = chat.calls
    assert call.system == PROMPTS.system("select_triples"), f"system prompt {call.system!r}"
    assert call.max_tokens == SELECT_TOKENS, f"max_tokens {call.max_tokens}"


def test_select_triples_wraps_key_drift_without_leaking_it() -> None:
    chat = keyed_chat({KEY: DRIFT_TWICE})
    with pytest.raises(SelectionLLMError) as raised:
        select_triples(QUESTION, chat)
    assert str(raised.value) == "select_triples returned no parseable object", (
        f"message {raised.value}"
    )
    assert isinstance(raised.value.__cause__, OutputParserException), (
        f"cause {raised.value.__cause__!r}"
    )


def test_select_triples_asks_again_after_key_drift() -> None:
    chat = keyed_chat({KEY: [DRIFTED_CHOICE_OUTPUT, triples_output("t1")]})
    chosen = select_triples(QUESTION, chat)
    assert chosen == [CONDUCTS.triple_id], f"chosen {chosen}"
    assert chat.calls == [chat.calls[0]] * 2, f"calls were {chat.calls}"


def test_select_triples_lets_transport_errors_propagate() -> None:
    timeout = openai.APITimeoutError(request=httpx2.Request("POST", LLM_URL))
    chat = keyed_chat({KEY: [timeout]})
    with pytest.raises(openai.APITimeoutError):
        select_triples(QUESTION, chat)


def test_answer_question_relabels_the_given_triples_from_t1() -> None:
    chat = keyed_chat({KEY: [answer_output("A desired future.", "t1")]})
    answer_question(QuestionTriples(question=QUESTION_TEXT, triples=[ENVISIONS]), chat)
    (call,) = chat.calls
    expected = (
        "Question: Why do commanders conduct planning?\n\n"
        "Triples:\n"
        "t1: (Commanders | envision | desired future)"
    )
    assert call.human == expected, f"sent {call.human!r}"
    assert call.system == PROMPTS.system("answer_question"), f"system prompt {call.system!r}"
    assert call.max_tokens == ANSWER_TOKENS, f"max_tokens {call.max_tokens}"


def test_answer_question_maps_cited_labels_in_list_order() -> None:
    output = answer_output("To envision a desired future.", "t2", "t9", "t1", "t1")
    chat = keyed_chat({KEY: [output]})
    answered = answer_question(QUESTION, chat)
    expected = AnsweredQuestion(
        answer="To envision a desired future.",
        used_ids=[CONDUCTS.triple_id, ENVISIONS.triple_id],
    )
    assert answered == expected, f"answered {answered}"


def test_answer_question_keeps_no_answer_when_not_answerable() -> None:
    output = '{"answerable": false, "answer": "planning", "used": ["t1"]}'
    chat = keyed_chat({KEY: [output]})
    answered = answer_question(QUESTION, chat)
    assert answered == AnsweredQuestion(answer=None, used_ids=[]), f"answered {answered}"


def test_answer_question_treats_a_blank_answer_as_none() -> None:
    output = '{"answerable": true, "answer": "  ", "used": ["t1"]}'
    chat = keyed_chat({KEY: [output]})
    answered = answer_question(QUESTION, chat)
    assert answered == AnsweredQuestion(answer=None, used_ids=[]), f"answered {answered}"


def test_answer_question_wraps_key_drift() -> None:
    chat = keyed_chat({KEY: DRIFT_TWICE})
    with pytest.raises(SelectionLLMError) as raised:
        answer_question(QUESTION, chat)
    assert str(raised.value) == "answer_question returned no parseable object", (
        f"message {raised.value}"
    )


def test_judge_answer_sends_question_reference_and_candidate() -> None:
    chat = keyed_chat({KEY: [verdict_output(correct=False)]})
    request = JudgeRequest(question=QUESTION_TEXT, reference=GOLD, candidate="To plan.")
    correct = judge_answer(request, chat)
    (call,) = chat.calls
    expected = (
        "Question: Why do commanders conduct planning?\n"
        "Reference answer: To envision a desired future.\n"
        "Candidate answer: To plan."
    )
    assert correct is False, f"verdict {correct}"
    assert call.human == expected, f"sent {call.human!r}"
    assert call.system == PROMPTS.system("judge_answer"), f"system prompt {call.system!r}"
    assert call.max_tokens == JUDGE_TOKENS, f"max_tokens {call.max_tokens}"


def test_judge_answer_wraps_key_drift() -> None:
    chat = keyed_chat({KEY: DRIFT_TWICE})
    request = JudgeRequest(question=QUESTION_TEXT, reference=GOLD, candidate="To plan.")
    with pytest.raises(SelectionLLMError) as raised:
        judge_answer(request, chat)
    assert str(raised.value) == "judge_answer returned no parseable object", (
        f"message {raised.value}"
    )


def test_judge_support_keeps_the_cited_triples_of_a_correct_answer() -> None:
    chat = keyed_chat(
        {
            KEY: [
                triples_output("t1", "t2"),
                answer_output("To envision a desired future.", "t2"),
                verdict_output(correct=True),
            ]
        }
    )
    judgement = judge_support(REQUEST, chat)
    expected = SupportJudgement(
        chosen_ids=[CONDUCTS.triple_id, ENVISIONS.triple_id],
        answer="To envision a desired future.",
        used_ids=[ENVISIONS.triple_id],
        correct=True,
    )
    assert judgement == expected, f"judgement {judgement}"
    humans = [call.human for call in chat.calls]
    assert len(humans) == len(CALLS_OF_A_FULL_JUDGEMENT), f"calls {humans}"
    assert "t1: (Commanders | conduct | planning)" in humans[1], f"answer message {humans[1]!r}"
    assert "t2: (Commanders | envision | desired future)" in humans[1], (
        f"answer message {humans[1]!r}"
    )
    assert "Reference answer: To envision a desired future." in humans[2], (
        f"judge message {humans[2]!r}"
    )
    assert GOLD not in humans[0], "the gold answer reached the select message"
    assert GOLD not in humans[1], "the gold answer reached the answer message"


def test_judge_support_stops_when_nothing_is_chosen() -> None:
    chat = keyed_chat({KEY: [triples_output()]})
    judgement = judge_support(REQUEST, chat)
    expected = SupportJudgement(chosen_ids=[], answer=None, used_ids=[], correct=False)
    assert judgement == expected, f"judgement {judgement}"
    assert len(chat.calls) == 1, f"calls {chat.calls}"


def test_judge_support_skips_the_grade_when_the_triples_do_not_answer() -> None:
    chat = keyed_chat({KEY: [triples_output("t1"), answer_output(None)]})
    judgement = judge_support(REQUEST, chat)
    expected = SupportJudgement(
        chosen_ids=[CONDUCTS.triple_id], answer=None, used_ids=[], correct=False
    )
    assert judgement == expected, f"judgement {judgement}"
    assert len(chat.calls) == len(["select", "answer"]), f"calls {chat.calls}"


def test_judge_support_keeps_a_wrong_answer_and_its_citations() -> None:
    chat = keyed_chat(
        {
            KEY: [
                triples_output("t1"),
                answer_output("To plan.", "t1"),
                verdict_output(correct=False),
            ]
        }
    )
    judgement = judge_support(REQUEST, chat)
    expected = SupportJudgement(
        chosen_ids=[CONDUCTS.triple_id],
        answer="To plan.",
        used_ids=[CONDUCTS.triple_id],
        correct=False,
    )
    assert judgement == expected, f"judgement {judgement}"


def test_judge_support_raises_when_a_later_call_fails() -> None:
    chat = keyed_chat({KEY: [triples_output("t1"), *DRIFT_TWICE]})
    with pytest.raises(SelectionLLMError) as raised:
        judge_support(REQUEST, chat)
    assert str(raised.value) == "answer_question returned no parseable object", (
        f"message {raised.value}"
    )


def test_judge_support_answers_from_the_chosen_triples_alone() -> None:
    chat = keyed_chat(
        {
            KEY: [
                triples_output("t2"),
                answer_output("To envision a desired future.", "t1"),
                verdict_output(correct=True),
            ]
        }
    )
    judgement = judge_support(REQUEST, chat)
    expected = (
        "Question: Why do commanders conduct planning?\n\n"
        "Triples:\n"
        "t1: (Commanders | envision | desired future)"
    )
    assert chat.calls[1].human == expected, f"answer message {chat.calls[1].human!r}"
    assert judgement.used_ids == [ENVISIONS.triple_id], f"judgement {judgement}"

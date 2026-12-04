from typing import Any

import pytest
from pydantic import ValidationError

from cq_generator.models import (
    CheckVerdict,
    GeneratedCQs,
    QAPair,
    ReanswerResult,
    Rephrased,
)


def test_qa_pair_normalizes_compatibility_characters() -> None:
    pair = QAPair(question="Ｑ１ – range?", answer="‘forty’")

    assert pair.question == "Q1 - range?", f"question was {pair.question!r}"
    assert pair.answer == "'forty'", f"answer was {pair.answer!r}"


def test_qa_pair_removes_soft_hyphens() -> None:
    pair = QAPair(question="co­operate?", answer="yes")

    assert pair.question == "cooperate?", f"question was {pair.question!r}"


def test_rephrased_keeps_null_fields() -> None:
    parsed = Rephrased.model_validate({"question": None, "answer": None})

    assert parsed.question is None, f"question was {parsed.question!r}"
    assert parsed.answer is None, f"answer was {parsed.answer!r}"


def test_rephrased_requires_both_keys() -> None:
    with pytest.raises(ValidationError):
        Rephrased.model_validate({"question": "q"})


@pytest.mark.parametrize("payload", [{}, {"cqs": []}, {"Questions": []}])
def test_generated_cqs_rejects_key_drift(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        GeneratedCQs.model_validate(payload)


def test_check_verdict_defaults_the_reason_to_none() -> None:
    verdict = CheckVerdict.model_validate({"defective": False})

    assert verdict.reason is None, f"reason was {verdict.reason!r}"


def test_check_verdict_requires_defective() -> None:
    with pytest.raises(ValidationError):
        CheckVerdict.model_validate({"reason": "x"})


def test_reanswer_result_normalizes_the_answer() -> None:
    result = ReanswerResult(answer="“40 km”")

    assert result.answer == '"40 km"', f"answer was {result.answer!r}"

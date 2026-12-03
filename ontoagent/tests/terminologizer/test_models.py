import pytest
from fake_chat import ACCEPT_OUTPUT, BE_KEY_OUTPUT, NO_VERDICT_OUTPUT
from pydantic import ValidationError

from terminologizer.models import GroundedVerdict, Triple, Triples


def test_triples_parses_the_output_contract() -> None:
    parsed = Triples.model_validate_json(
        '{"triples":[{"subject":"a","predicate":"be","object":"b"}]}'
    )
    assert parsed.triples == [Triple(subject="a", predicate="be", object="b")], (
        f"parsed {parsed.triples}"
    )


def test_triples_rejects_a_triple_without_predicate() -> None:
    with pytest.raises(ValidationError):
        Triples.model_validate_json(BE_KEY_OUTPUT)


@pytest.mark.parametrize("drifted", ["{}", '{"triple": []}'])
def test_triples_rejects_key_drift(drifted: str) -> None:
    with pytest.raises(ValidationError):
        Triples.model_validate_json(drifted)


def test_grounded_verdict_parses_the_output_contract() -> None:
    verdict = GroundedVerdict.model_validate_json(ACCEPT_OUTPUT)
    assert verdict.grounded is True, f"grounded was {verdict.grounded}"
    assert verdict.reason, "reason is empty"


def test_grounded_verdict_rejects_key_drift() -> None:
    with pytest.raises(ValidationError):
        GroundedVerdict.model_validate_json(NO_VERDICT_OUTPUT)

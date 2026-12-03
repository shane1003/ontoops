import pytest
from pydantic import ValidationError

from app.config import AppSettings

OVERRIDE = 4
BELOW_MIN_CONCURRENCY = 0


def test_concurrency_comes_from_env(monkeypatch):
    monkeypatch.setenv("CQ_CHECK_CONCURRENCY", str(OVERRIDE))

    assert AppSettings(_env_file=None).cq_check_concurrency == OVERRIDE


def test_concurrency_below_one_is_rejected(monkeypatch):
    monkeypatch.setenv("CQ_CHECK_CONCURRENCY", str(BELOW_MIN_CONCURRENCY))

    with pytest.raises(ValidationError, match="greater than 0"):
        AppSettings(_env_file=None)

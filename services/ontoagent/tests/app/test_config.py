import pytest
from pydantic import ValidationError

from app.config import AppSettings

OVERRIDE = 4
BELOW_MIN_CONCURRENCY = 0


def test_concurrency_comes_from_env(monkeypatch):
    monkeypatch.setenv("TRIPLE_MAP_CONCURRENCY", str(OVERRIDE))

    assert AppSettings(_env_file=None).triple_map_concurrency == OVERRIDE


def test_concurrency_below_one_is_rejected(monkeypatch):
    monkeypatch.setenv("TRIPLE_MAP_CONCURRENCY", str(BELOW_MIN_CONCURRENCY))

    with pytest.raises(ValidationError, match="greater than 0"):
        AppSettings(_env_file=None)

from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ontorouter.api import create_app
from ontorouter.config import (
    BATCH_MAX_ITEMS,
    LEXICAL_MIN_SCORE,
    SUGGESTION_COUNT_MAX,
    TERM_MAX_LENGTH,
)
from ontorouter.routing import Router

SNAPSHOT_FILES = 3
MIN_SUGGESTION_COUNT = 1
BLANK_TERM = "   "


@pytest.fixture
def client(router: Router) -> TestClient:
    return TestClient(create_app(router))


def test_get_lookup_shape(client: TestClient) -> None:
    body = client.get("/lookup", params={"term": "grace perod"}).json()
    assert body["term"] == "grace perod", f"term not echoed: {body['term']!r}"
    assert body["results"] == [], f"a typo has no confirmed result, got {body['results']}"
    assert set(body["suggestions"]) == {"lexical"}, (
        f"suggestion channels: {set(body['suggestions'])}"
    )
    top_score = body["suggestions"]["lexical"][0]["score"]
    assert top_score > LEXICAL_MIN_SCORE, f"top suggestion {top_score} is not above the threshold"
    assert body["meta"] == {"tiers_executed": ["exact", "lexical"]}, f"meta was {body['meta']}"


def test_post_lookup_keeps_order_and_reads_k_tiers_from_body(client: TestClient) -> None:
    response = client.post("/lookup", json={"terms": ["pay to", "lapse"], "tiers": "exact"})
    items = response.json()["items"]
    terms = [item["term"] for item in items]
    assert terms == ["pay to", "lapse"], f"batch order was not kept: {terms}"
    term_type = items[1]["results"][0]["term_type"]
    assert term_type == "DATA_PROP", f"lapse should be a data property, got {term_type}"
    assert all(item["suggestions"]["lexical"] == [] for item in items), (
        "exact tier must not suggest"
    )


@pytest.mark.parametrize(
    "params",
    [
        {"term": ""},
        {"term": BLANK_TERM},
        {"term": "x" * (TERM_MAX_LENGTH + 1)},
        {"term": "a", "k": MIN_SUGGESTION_COUNT - 1},
        {"term": "a", "k": SUGGESTION_COUNT_MAX + 1},
        {"term": "a", "tiers": "semantic"},
    ],
)
def test_get_rejects(client: TestClient, params: dict[str, str | int]) -> None:
    status = client.get("/lookup", params=params).status_code
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY, f"{params} was answered with {status}"


@pytest.mark.parametrize(
    "terms",
    [
        [],
        ["a"] * (BATCH_MAX_ITEMS + 1),
        ["ok", BLANK_TERM],
        ["x" * (TERM_MAX_LENGTH + 1)],
    ],
)
def test_post_rejects(client: TestClient, terms: list[str]) -> None:
    status = client.post("/lookup", json={"terms": terms}).status_code
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY, f"a batch of {len(terms)} got {status}"


def test_boundaries_accepted(client: TestClient) -> None:
    longest = client.get(
        "/lookup", params={"term": "x" * TERM_MAX_LENGTH, "k": SUGGESTION_COUNT_MAX}
    )
    assert longest.status_code == HTTPStatus.OK, (
        f"longest term and largest k got {longest.status_code}"
    )
    fullest = client.post(
        "/lookup", json={"terms": ["a"] * BATCH_MAX_ITEMS, "k": MIN_SUGGESTION_COUNT}
    )
    assert fullest.status_code == HTTPStatus.OK, f"a full batch got {fullest.status_code}"


def test_health_and_env_loading(ttl_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TTL_DIR", str(ttl_dir))
    body = TestClient(create_app()).get("/health").json()
    assert body["status"] == "ok", f"health status was {body['status']}"
    assert body["files"] == SNAPSHOT_FILES, f"loaded {body['files']} files, not {SNAPSHOT_FILES}"


def test_an_empty_ttl_dir_starts_and_reports_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TTL_DIR", str(tmp_path))
    body = TestClient(create_app()).get("/health").json()
    assert body == {"status": "ok", "files": 0, "keys": 0}, f"empty TTL_DIR health was {body}"
    assert "no snapshots" in caplog.text, "an empty TTL_DIR must be logged as a warning"

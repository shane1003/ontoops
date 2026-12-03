"""HTTP surface: the v1 ``/lookup`` contract over the TTL store."""

import logging
from dataclasses import replace
from enum import StrEnum
from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel, ConfigDict, Field

from ontorouter.config import (
    BATCH_MAX_ITEMS,
    SUGGESTION_COUNT_DEFAULT,
    SUGGESTION_COUNT_MAX,
    TERM_MAX_LENGTH,
    Settings,
)
from ontorouter.routing import Options, Router, Suggestion
from ontorouter.store import Row, TtlStore, files_under

logger = logging.getLogger(__name__)


class Tiers(StrEnum):
    EXACT = "exact"
    LEXICAL = "lexical"


Term = Annotated[str, Field(min_length=1, max_length=TERM_MAX_LENGTH, pattern=r"\S")]
SuggestionCount = Annotated[
    int,
    Field(
        ge=1,
        le=SUGGESTION_COUNT_MAX,
        description=(
            f"Most lexical suggestions per term, 1-{SUGGESTION_COUNT_MAX}. "
            "`results` is never capped."
        ),
    ),
]
TiersField = Annotated[
    Tiers,
    Field(
        description=(
            "`exact` returns confirmed matches only; `lexical` also suggests near labels, "
            "such as the right spelling of a typo."
        ),
    ),
]
NOT_VALID = {
    "description": (
        f"A term is blank or over {TERM_MAX_LENGTH} characters, `k` is outside "
        f"1-{SUGGESTION_COUNT_MAX}, `tiers` is unknown, or a batch is outside 1-{BATCH_MAX_ITEMS}"
    )
}


class LookupQuery(BaseModel):
    term: Annotated[
        Term,
        Field(
            description=f"The term to route, as written; up to {TERM_MAX_LENGTH} characters.",
            examples=["Grace Period", "grace perod", "lapses"],
        ),
    ]
    k: SuggestionCount = SUGGESTION_COUNT_DEFAULT
    tiers: TiersField = Tiers.LEXICAL


class BatchLookupRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"terms": ["Grace Period", "grace perod"], "k": 5, "tiers": "lexical"}]
        }
    )

    terms: Annotated[
        list[Term],
        Field(
            min_length=1,
            max_length=BATCH_MAX_ITEMS,
            description=(
                f"1-{BATCH_MAX_ITEMS} terms, each as in `GET /lookup`; answered in this order."
            ),
        ),
    ]
    k: SuggestionCount = SUGGESTION_COUNT_DEFAULT
    tiers: TiersField = Tiers.LEXICAL


class Suggestions(BaseModel):
    lexical: list[Suggestion]


class Meta(BaseModel):
    tiers_executed: list[str]


class LookupResponse(BaseModel):
    term: str
    normalized_key: str
    results: list[Row]
    suggestions: Suggestions
    meta: Meta


class BatchLookupResponse(BaseModel):
    items: list[LookupResponse]


class Health(BaseModel):
    status: str
    files: int
    keys: int


def default_router() -> Router:
    """Loads the store named by the environment.

    Returns:
        A router over every run directory under ``TTL_DIR``.
    """
    settings = Settings()  # pyright: ignore[reportCallIssue]
    files = files_under(settings.ttl_dir)
    if not files:
        logger.warning(
            "no snapshots under %s: expected */*.tbox.ttl or */*.abox.ttl", settings.ttl_dir
        )
    store = TtlStore(files)
    logger.info("loaded %d files, %d keys", len(store.files), store.key_count)
    defaults = Options(
        min_score=settings.lexical_min_score, candidate_keys=settings.lexical_candidate_keys
    )
    return Router(store, defaults)


def create_app(router: Router | None = None) -> FastAPI:
    """Builds the application.

    Args:
        router: The router to serve; loaded from the environment when omitted.

    Returns:
        The FastAPI application.
    """
    routing = router or default_router()
    app = FastAPI(
        title="OntoRouter",
        version="0.1.0",
        description=(
            "Tells which graphs hold a term, and under which IRI, from the TBox and ABox "
            "snapshots of the pipeline runs. Graphs are not merged or traversed: each answer is "
            "an entry point for the caller.\n\n"
            "A term is matched after lower-casing, collapsing spaces, `_` and `-`, dropping "
            "parentheticals and folding plurals, so `Grace_Period` and `grace periods` both find "
            "`grace period`."
        ),
        openapi_tags=[
            {"name": "lookup", "description": "Route terms to graphs and IRIs."},
            {"name": "ops", "description": "Health and what is loaded."},
        ],
    )

    def run(term: str, query: LookupQuery | BatchLookupRequest) -> LookupResponse:
        outcome = routing.lookup(
            term, replace(routing.defaults, k=query.k, tiers=query.tiers.value)
        )
        return LookupResponse(
            term=term,
            normalized_key=outcome.normalized_key,
            results=outcome.results,
            suggestions=Suggestions(lexical=outcome.lexical),
            meta=Meta(tiers_executed=outcome.tiers_executed),
        )

    @app.get("/health", tags=["ops"], summary="Report the loaded snapshot files and labels")
    def health() -> Health:
        """Counts the snapshot files read at start and the distinct normalized labels."""
        return Health(status="ok", files=len(routing.store.files), keys=routing.store.key_count)

    @app.get(
        "/lookup",
        tags=["lookup"],
        summary="Route one term",
        responses={422: NOT_VALID},
    )
    def lookup_one(query: Annotated[LookupQuery, Query()]) -> LookupResponse:
        """Finds every graph and IRI whose label matches the term.

        `results` holds the confirmed matches, one per graph and IRI, preferred labels first.
        `suggestions.lexical` holds near labels best `score` first, never repeating a result;
        a typo such as `grace perod` gets no result but suggests `grace period`.

        Each item carries `graph_id` (the run, such as `sen/r0`), `iri`, `term_type`
        (`CLASS`, `OBJECT_PROP`, `DATA_PROP` or `INDIVIDUAL`), `label_form` (`PREF`, `ALTER`
        or `HIDDEN`, the label that matched) and `pref_label` (null when the term has none).
        A suggestion adds `score`, from 0 to 1.
        """
        return run(query.term, query)

    @app.post(
        "/lookup",
        tags=["lookup"],
        summary="Route many terms at once",
        responses={422: NOT_VALID},
    )
    def lookup_batch(body: BatchLookupRequest) -> BatchLookupResponse:
        """Answers each term as `GET /lookup` would, in `items` in the order of `terms`.

        One invalid term rejects the whole batch.
        """
        return BatchLookupResponse(items=[run(term, body) for term in body.terms])

    return app

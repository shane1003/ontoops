from functools import cache
from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
# libpq waits forever by default; a bounded wait keeps request threads off an unresponsive DB.
DB_CONNECT_TIMEOUT_SECONDS = 5
REVIEWER_GROUNDED = "check_grounded"
ACTION_ACCEPT = "accept"
ACTION_REJECT = "reject"
# An allowlist: a review with any other action keeps its draft out of the product table.
PASSING_ACTIONS = (ACTION_ACCEPT,)
ROUND_SOURCE = "source"
ROUND_CONCEPT = "concept"
KIND_TERM = "term"
KIND_PREDICATE = "predicate"
DECIDED_BY_RULE = "rule"
DECIDED_BY_LLM = "llm"
# A cluster whose kind call failed; it keeps the fired rule's kind so tbox-draft can run.
DECIDED_BY_FALLBACK = "fallback"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/ontoops"
    # Empty skips the consistency check; the check posts the TBox and ABox to this service.
    hermit_endpoint: str = "http://localhost:48673"
    # Empty skips the OOPS! scan; the scan posts the whole TBox to this address.
    oops_endpoint: str = ""
    # Defaults measured on one H100 serving only gemma-4-31b-it.
    triple_map_concurrency: PositiveInt = 16
    triple_check_concurrency: PositiveInt = 16
    concept_concurrency: PositiveInt = 8
    ontoagent_db_pool_max_size: PositiveInt = 16


@cache
def get_app_settings() -> AppSettings:
    return AppSettings()


DB_POOL_MAX_SIZE = get_app_settings().ontoagent_db_pool_max_size
TRIPLE_MAP_CONCURRENCY = get_app_settings().triple_map_concurrency
TRIPLE_CHECK_CONCURRENCY = get_app_settings().triple_check_concurrency
CONCEPT_CONCURRENCY = get_app_settings().concept_concurrency

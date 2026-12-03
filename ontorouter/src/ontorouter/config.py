"""Settings and the limits the HTTP contract and the lexical channel share."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

TERM_MAX_LENGTH = 256
BATCH_MAX_ITEMS = 100
SUGGESTION_COUNT_DEFAULT = 5
SUGGESTION_COUNT_MAX = 50
LEXICAL_MIN_SCORE = 0.75  # v1 eval: every injected typo matched, no out-of-domain query did
LEXICAL_CANDIDATE_KEYS = 20


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ttl_dir: Path
    lexical_min_score: float = LEXICAL_MIN_SCORE
    lexical_candidate_keys: int = LEXICAL_CANDIDATE_KEYS

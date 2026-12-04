from functools import cache
from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/ontoops"
    # 기본값: H100 1장, gemma-4-31b-it 단독 측정
    cq_check_concurrency: PositiveInt = 32
    cq_generate_concurrency: PositiveInt = 16
    cq_generation_db_pool_max_size: PositiveInt = 16


@cache
def get_app_settings() -> AppSettings:
    return AppSettings()


SCHEMA_PATH = Path(__file__).parent / "schema.sql"
# libpq 기본값은 무한 대기다. 응답 없는 DB에 요청 스레드가 매달리지 않게 끊는다
DB_CONNECT_TIMEOUT_SECONDS = 5
DB_POOL_MAX_SIZE = get_app_settings().cq_generation_db_pool_max_size
CQ_CHECK_CONCURRENCY = get_app_settings().cq_check_concurrency
CQ_GENERATE_CONCURRENCY = get_app_settings().cq_generate_concurrency
# 이 차수 이상인 draft는 reject를 받아도 수리하지 않는다. 수리-재검사가 끝없이 돌지 않게 묶는다
MAX_REFINE_ROUNDS = 3
REVIEWER_ILL_POSED = "check_ill_posed"
REVIEWER_COMPOSITE_QUESTION = "check_composite_question"
REVIEWER_COMPOSITE_ANSWER = "check_composite_answer"
REVIEWER_HUMAN = "human"
ACTION_ACCEPT = "accept"
ACTION_REJECT = "reject"
ACTION_NOTE = "note"
ACTION_REWRITE = "rewrite"
ACTION_REANSWER = "reanswer"
# 앞 검사가 막으면 뒤 검사를 하지 않는다
CHECK_ORDER = (REVIEWER_ILL_POSED, REVIEWER_COMPOSITE_QUESTION, REVIEWER_COMPOSITE_ANSWER)
# 허용 목록이다. 모르는 action은 승격을 막는다
PASSING_ACTIONS = (ACTION_ACCEPT, ACTION_NOTE)
REGENERATING_ACTIONS = (ACTION_REWRITE, ACTION_REANSWER)

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.schema import create_schema
from app.store import Store

PARAGRAPH_CONTRACT_SQL = """
CREATE TABLE paragraph (
    paragraph_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  uuid NOT NULL,
    seq          int NOT NULL,
    heading_path text[] NOT NULL,
    pages        int[] NOT NULL,
    text         text NOT NULL,
    UNIQUE (document_id, seq)
)
"""

CQ_PRODUCT_CONTRACT_SQL = """
CREATE TABLE cq_product (
    cq_id        uuid PRIMARY KEY,
    paragraph_id uuid NOT NULL REFERENCES paragraph (paragraph_id),
    question     text NOT NULL,
    answer       text NOT NULL
)
"""


@pytest.fixture
def store() -> Iterator[Store]:
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not set; database tests need a real PostgreSQL")
    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    conninfo = make_conninfo(dsn, options=f"-c search_path={schema}")
    test_store = Store(conninfo=conninfo)
    with test_store.connection() as conn:
        conn.execute(PARAGRAPH_CONTRACT_SQL)
        conn.execute(CQ_PRODUCT_CONTRACT_SQL)
    create_schema(conninfo)
    yield test_store
    test_store.pool.close()
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

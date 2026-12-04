import psycopg

from app.config import DB_CONNECT_TIMEOUT_SECONDS, SCHEMA_PATH


def create_schema(conninfo: str) -> None:
    """Runs schema.sql on the database; its statements create only what is missing."""
    with psycopg.connect(conninfo, connect_timeout=DB_CONNECT_TIMEOUT_SECONDS) as conn:
        conn.execute(SCHEMA_PATH.read_bytes())

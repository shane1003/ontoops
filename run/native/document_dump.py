"""Read-only export of a document's rows and stored snapshot Turtle."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

# Explicit ownership paths also cover cross-service links without foreign keys.
DIRECT = (
    "document", "paragraph", "concept_cluster", "concept_gray_pair", "concept_triple",
    "concept_node", "concept_word", "onto_entity_draft", "onto_property_draft",
    "onto_edge_draft", "onto_verification", "onto_snapshot", "onto_entity",
    "onto_property", "onto_edge",
)
BY_PARAGRAPH = (
    "cq_draft", "cq_product", "triple_draft", "triple_product", "paragraph_unmapped",
    "concept_selection", "concept_paragraph_word",
)
PARENTS = {
    "cq_review": ("draft_id", "cq_draft", "draft_id"),
    "triple_review": ("draft_id", "triple_draft", "draft_id"),
    "concept_cluster_member": ("cluster_id", "concept_cluster", "cluster_id"),
    "concept_name": ("cluster_id", "concept_cluster", "cluster_id"),
    "concept_triple_source": ("concept_triple_id", "concept_triple", "concept_triple_id"),
    "concept_definition": ("triple_id", "triple_product", "triple_id"),
    "concept_node_relation": ("first_node_id", "concept_node", "node_id"),
    "concept_word_source": ("word_id", "concept_word", "word_id"),
    "concept_triple_word": ("triple_id", "triple_product", "triple_id"),
    "concept_triple_kind": ("triple_id", "triple_product", "triple_id"),
    "concept_cluster_kind": ("cluster_id", "concept_cluster", "cluster_id"),
    "onto_entity_source": ("entity_id", "onto_entity_draft", "entity_id"),
    "onto_property_source": ("property_id", "onto_property_draft", "property_id"),
    "onto_edge_source": ("edge_id", "onto_edge_draft", "edge_id"),
}


def ownership(table: str) -> str:
    """Return a filter with exactly one document-id parameter; names are constants."""
    if table in DIRECT:
        return "document_id = %s"
    if table in BY_PARAGRAPH:
        return "paragraph_id IN (SELECT paragraph_id FROM paragraph WHERE document_id = %s)"
    column, parent, key = PARENTS[table]
    return f"{column} IN (SELECT {key} FROM {parent} WHERE {ownership(parent)})"


def database_url() -> str:
    """Read the environment loaded by uv run --env-file .env."""
    value = os.environ.get("DATABASE_URL")
    if not value:
        raise ValueError("Set DATABASE_URL in run/.env and use uv run --env-file .env")
    return value


@contextmanager
def database_connection(url: str):
    import psycopg

    try:
        with psycopg.connect(url, connect_timeout=10) as connection:
            yield connection
    except psycopg.Error as error:
        raise ValueError(
            "Database connection or dump failed; check DATABASE_URL, access and schema. "
            "After a completed run, retry with --dump-only --document-id <uuid>."
        ) from error


def check_database(url: str) -> None:
    with database_connection(url) as connection, connection.cursor() as cursor:
        cursor.execute("SELECT 1")


def dump_document(document_id: str, url: str, runs_dir: Path) -> Path:
    """Export all 36 tables from one consistent, read-only database snapshot.

    PostgreSQL JSON encoding preserves arrays and nulls, renders UUID/timestamps as strings,
    and represents bytea (the original PDF) as a PostgreSQL hex string. Publish files only
    after every query succeeds. No connection string is written to the output.
    """
    document = UUID(document_id)
    runs_dir.mkdir(parents=True, exist_ok=True)
    destination = runs_dir / str(document)
    tables = sorted((*DIRECT, *BY_PARAGRAPH, *PARENTS))
    counts = {}
    with TemporaryDirectory(prefix=f".{document}-", dir=runs_dir) as temporary:
        staging = Path(temporary)
        with database_connection(url) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                cursor.execute("SELECT 1 FROM document WHERE document_id = %s", (document,))
                if cursor.fetchone() is None:
                    raise ValueError(f"Document {document} does not exist in the database")
                for table in tables:
                    # All identifiers are fixed above, never supplied by a user.
                    cursor.execute(
                        f"SELECT row_to_json(exported_row)::text FROM "
                        f"(SELECT * FROM {table} WHERE {ownership(table)}) AS exported_row",
                        (document,),
                    )
                    counts[table] = 0
                    with (staging / f"{table}.jsonl").open("w", encoding="utf-8") as output:
                        for (record,) in cursor:
                            output.write(record + "\n")
                            counts[table] += 1
                            if table == "onto_snapshot":
                                snapshot = json.loads(record)
                                snapshot_id = UUID(snapshot["snapshot_id"])
                                for kind in ("tbox", "abox", "prov", "derived"):
                                    (staging / f"{snapshot_id}.{kind}.ttl").write_text(
                                        snapshot[f"{kind}_ttl"], encoding="utf-8"
                                    )
        (staging / "manifest.json").write_text(
            json.dumps({"document_id": str(document), "tables": counts}, indent=2) + "\n",
            encoding="utf-8",
        )
        destination.mkdir(exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda item: item.name == "manifest.json"):
            path.replace(destination / path.name)
    return destination

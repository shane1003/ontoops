import json
import os
import re
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import document_dump
import run_document

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = "6f1c2a4e-0000-4000-8000-000000000001"


class DocumentDumpTest(unittest.TestCase):
    def test_every_schema_table_has_one_document_filter(self):
        schemas = [ROOT / service / "src/app/schema.sql" for service in ("ontoagent", "cq-generation")]
        tables = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", "\n".join(p.read_text() for p in schemas))
        exported = (*document_dump.DIRECT, *document_dump.BY_PARAGRAPH, *document_dump.PARENTS)
        self.assertCountEqual(tables, exported)
        for table in exported:
            self.assertEqual(document_dump.ownership(table).count("%s"), 1)

    def test_filters_exclude_another_document_in_every_table(self):
        tables = (*document_dump.DIRECT, *document_dump.BY_PARAGRAPH, *document_dump.PARENTS)
        columns = {table: {"marker"} for table in tables}
        for table in document_dump.DIRECT:
            columns[table].add("document_id")
        columns["paragraph"].add("paragraph_id")
        for table in document_dump.BY_PARAGRAPH:
            columns[table].add("paragraph_id")
        for table, (column, parent, key) in document_dump.PARENTS.items():
            columns[table].add(column)
            columns[parent].add(key)
        with sqlite3.connect(":memory:") as connection:
            for table, names in columns.items():
                names = sorted(names)
                connection.execute(f"CREATE TABLE {table} ({', '.join(names)})")
                for owner in ("requested-document", "other-document"):
                    connection.execute(
                        f"INSERT INTO {table} VALUES ({', '.join('?' for _ in names)})",
                        [owner] * len(names),
                    )
            for table in tables:
                with self.subTest(table=table):
                    rows = connection.execute(
                        f"SELECT marker FROM {table} WHERE "
                        + document_dump.ownership(table).replace("%s", "?"),
                        ("requested-document",),
                    ).fetchall()
                    self.assertEqual(rows, [("requested-document",)])

    def test_dump_only_does_not_call_pipeline(self):
        with (
            mock.patch.object(document_dump, "database_url", return_value="unused"),
            mock.patch.object(document_dump, "check_database"),
            mock.patch.object(document_dump, "dump_document") as dump,
            mock.patch.object(run_document, "run") as pipeline,
        ):
            run_document.main(["--document-id", DOCUMENT, "--dump-only"])
        pipeline.assert_not_called()
        dump.assert_called_once_with(DOCUMENT, "unused", run_document.RUNS_DIR)

    def test_dump_exports_stored_turtle_and_publishes_only_after_success(self):
        snapshot = "6f1c2a4e-0000-4000-8000-000000000002"
        record = {"snapshot_id": snapshot, "tbox_ttl": "# TBox\n", "abox_ttl": "# ABox\n", "prov_ttl": "# PROV\n", "derived_ttl": "# Derived\n"}
        cursor = mock.MagicMock()
        cursor.fetchone.return_value = (1,)
        current = []

        def execute(query, params=None):
            current[:] = [query]
            if params is not None:
                self.assertEqual(str(params[0]), DOCUMENT)

        cursor.execute.side_effect = execute
        cursor.__iter__.side_effect = lambda: iter(
            [(json.dumps(record),)] if "FROM onto_snapshot WHERE" in current[0] else []
        )
        connection = mock.MagicMock()
        connection.cursor.return_value.__enter__.return_value = cursor
        with TemporaryDirectory() as temporary, mock.patch.object(document_dump, "database_connection") as connect:
            connect.return_value.__enter__.return_value = connection
            output = document_dump.dump_document(DOCUMENT, "unused", Path(temporary))
            self.assertEqual(len(list(output.glob("*.jsonl"))), 36)
            self.assertEqual((output / f"{snapshot}.tbox.ttl").read_text(), record["tbox_ttl"])
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["tables"]["onto_snapshot"], 1)
            cursor.execute.side_effect = RuntimeError("query failed")
            with self.assertRaises(RuntimeError):
                document_dump.dump_document(DOCUMENT, "unused", Path(temporary))
            self.assertEqual((output / f"{snapshot}.tbox.ttl").read_text(), record["tbox_ttl"])

    def test_database_url_uses_environment(self):
        with mock.patch.dict(os.environ, {"DATABASE_URL": "environment-value"}):
            self.assertEqual(document_dump.database_url(), "environment-value")

    def test_missing_database_url_explains_uv_setup(self):
        for value in ({}, {"DATABASE_URL": ""}):
            with mock.patch.dict(os.environ, value, clear=True):
                with self.assertRaisesRegex(ValueError, "run/.env"):
                    document_dump.database_url()

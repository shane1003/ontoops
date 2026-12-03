import json
import re
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import document_dump
import run_document
from run_document import STAGES

FLOW = Path(__file__).parents[1] / "windmill/f/ontoops/pipeline/main.flow/flow.yaml"
DOCUMENT_ID = "6f1c2a4e-0000-4000-8000-000000000001"


class StageServer(HTTPServer):
    """Stands in for both services; answers 200 unless a reply is queued for the path.

    A queued None drops the connection without an HTTP answer.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), StageHandler)
        self.calls: list[str] = []
        self.queued: dict[str, list[tuple[int, dict[str, object]] | None]] = {}

    def reply_for(self, path: str) -> tuple[int, dict[str, object]] | None:
        if self.queued.get(path):
            return self.queued[path].pop(0)
        return HTTPStatus.OK, {"document_id": DOCUMENT_ID, "passed": True}


class StageHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, StageServer), "the handler runs under StageServer"
        self.rfile.read(int(self.headers["Content-Length"]))
        server.calls.append(self.path)
        answer = server.reply_for(self.path)
        if answer is None:
            self.close_connection = True
            return
        status, reply = answer
        body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class RunDocumentTest(unittest.TestCase):
    def test_stages_match_the_windmill_flow(self) -> None:
        flow_paths = re.findall(r"value: (indexing/[a-z-]+)", FLOW.read_text())
        self.assertEqual([path for _, path in STAGES], flow_paths)

    def serve(self) -> StageServer:
        server = StageServer()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def run_against(self, server: StageServer) -> tuple[int | str | None, str]:
        base = f"http://127.0.0.1:{server.server_port}"
        with (
            mock.patch.object(document_dump, "database_url", return_value="unused"),
            mock.patch.object(document_dump, "check_database"),
            TemporaryDirectory() as runs_dir,
            mock.patch.object(run_document, "RUNS_DIR", Path(runs_dir)),
            mock.patch.object(run_document, "BACKOFF_SECONDS", (0,)),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()) as stderr,
            self.assertRaises(SystemExit) as exit_info,
        ):
            run_document.main(
                [
                    "--document-id",
                    DOCUMENT_ID,
                    "--cq-url",
                    f"{base}/cq",
                    "--ontoagent-url",
                    f"{base}/ontoagent",
                ]
            )
        return exit_info.exception.code, stderr.getvalue()

    def test_retries_no_answer_and_stops_without_promote_when_verify_fails(self) -> None:
        server = self.serve()
        server.queued["/ontoagent/indexing/concept-kind"] = [None, None]
        server.queued["/ontoagent/indexing/tbox-verify"] = [(HTTPStatus.OK, {"passed": False})]
        code, stderr = self.run_against(server)
        self.assertEqual(code, 1)
        self.assertIn("tbox-verify: passed is not true", stderr)
        self.assertEqual(server.calls.count("/ontoagent/indexing/concept-kind"), 3)
        self.assertEqual(server.calls[0], "/cq/indexing/paragraph-extract")
        self.assertEqual(server.calls[-1], "/ontoagent/indexing/tbox-verify")
        self.assertNotIn("/ontoagent/indexing/tbox-promote", server.calls)

    def test_stops_at_once_on_a_5xx(self) -> None:
        server = self.serve()
        server.queued["/ontoagent/indexing/concept-kind"] = [(HTTPStatus.BAD_GATEWAY, {})]
        code, stderr = self.run_against(server)
        self.assertEqual(code, 1)
        self.assertIn("concept-kind: attempt 1 got HTTP 502", stderr)
        self.assertEqual(server.calls[-1], "/ontoagent/indexing/concept-kind")


if __name__ == "__main__":
    unittest.main()

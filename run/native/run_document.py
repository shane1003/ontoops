"""Runs every stage of one document against the two services, without Windmill."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from http import HTTPStatus
from pathlib import Path

CQ = "cq"
ONTOAGENT = "ontoagent"
# The order of run/windmill/f/ontoops/pipeline/main.flow/flow.yaml; a test keeps them equal.
STAGES: tuple[tuple[str, str], ...] = (
    (CQ, "indexing/paragraph-extract"),
    (CQ, "indexing/cq-generate"),
    (CQ, "indexing/cq-refine"),
    (CQ, "indexing/cq-promote"),
    (ONTOAGENT, "indexing/triple-map"),
    (ONTOAGENT, "indexing/triple-review"),
    (ONTOAGENT, "indexing/triple-promote"),
    (ONTOAGENT, "indexing/concept-support"),
    (ONTOAGENT, "indexing/concept-lexicon"),
    (ONTOAGENT, "indexing/concept-cluster"),
    (ONTOAGENT, "indexing/concept-prefer"),
    (ONTOAGENT, "indexing/concept-verify"),
    (ONTOAGENT, "indexing/concept-structure"),
    (ONTOAGENT, "indexing/concept-kind"),
    (ONTOAGENT, "indexing/concept-classify"),
    (ONTOAGENT, "indexing/tbox-draft"),
    (ONTOAGENT, "indexing/tbox-verify"),
    (ONTOAGENT, "indexing/tbox-promote"),
)
PATHS = [path for _, path in STAGES]
REGISTER = "indexing/documents"
VERIFY = "indexing/tbox-verify"
PROMOTE = "indexing/tbox-promote"
RETRIES = 3
# A restarting service or a briefly overloaded model endpoint answers again within a minute.
BACKOFF_SECONDS = (5, 15, 45)
# Stages call models for minutes; the hour only bounds a call that hangs.
TIMEOUT_SECONDS = 3600
RUNS_DIR = Path("runs")


class RunError(Exception):
    pass


def send(request: urllib.request.Request) -> tuple[int, str]:
    """Returns the status and body; status 0 when no HTTP answer came at all."""
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        return 0, str(error)


def log(args: argparse.Namespace, record: dict[str, object]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with (RUNS_DIR / f"{args.document_id}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def register(args: argparse.Namespace) -> str:
    """Uploads the PDF once (registration is not idempotent) and returns the document id."""
    boundary = uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\n{args.name}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="document.pdf"'
        "\r\nContent-Type: application/pdf\r\n\r\n"
    )
    body = head.encode() + args.pdf.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{args.cq_url}/{REGISTER}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    status, answer = send(request)
    if status != HTTPStatus.OK:
        raise RunError(f"{REGISTER}: HTTP {status} {answer}")
    return json.loads(answer)["document_id"]


def call_stage(args: argparse.Namespace, stage: tuple[str, str]) -> dict[str, object]:
    """Posts one stage; retries only a call that got no HTTP answer, stops on any other status.

    Stages are idempotent on the server, so a retry never duplicates work. A 5xx is the service's
    own verdict, such as too many failed model calls, so calling again would only repeat it.
    """
    service, path = stage
    base = args.cq_url if service == CQ else args.ontoagent_url
    payload = {"document_id": args.document_id}
    if path == PROMOTE:
        payload["base_iri"] = args.base_iri
    request = urllib.request.Request(
        f"{base}/{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(1, RETRIES + 2):
        started = time.monotonic()
        status, body = send(request)
        seconds = round(time.monotonic() - started, 1)
        log(
            args,
            {"stage": path, "attempt": attempt, "status": status, "seconds": seconds, "body": body},
        )
        if HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES:
            print(f"{path:<28} {seconds:>8}s  {body}")
            return json.loads(body)
        if status != 0 or attempt > RETRIES:
            raise RunError(f"{path}: attempt {attempt} got HTTP {status} {body}")
        time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS)) - 1])
    raise RunError(f"{path}: no attempt left")


def run(args: argparse.Namespace) -> None:
    """Registers the PDF unless resuming, then runs the stages from args.start in order."""
    if args.document_id is None:
        args.document_id = register(args)
        print(f"document {args.document_id}")
    for stage in STAGES[PATHS.index(args.start) :]:
        answer = call_stage(args, stage)
        if stage[1] == VERIFY and answer.get("passed") is not True:
            raise RunError(f"{VERIFY}: passed is not true, not promoting")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dump-only", action="store_true",
        help="export an existing document without running stages",
    )
    parser.add_argument("pdf", nargs="?", type=Path, metavar="PDF_PATH")
    parser.add_argument("--name", help="document name, default the PDF file name")
    parser.add_argument("--cq-url", default="http://localhost:48674/api/v1")
    parser.add_argument("--ontoagent-url", default="http://localhost:48675/api/v1")
    parser.add_argument("--base-iri", default="http://ontoops.local/default/")
    parser.add_argument("--document-id", help="resume this document instead of registering")
    parser.add_argument("--from", dest="start", choices=PATHS, default=PATHS[0])
    args = parser.parse_args(argv)
    if (args.pdf is None) == (args.document_id is None):
        parser.error("give either PDF_PATH or --document-id")
    if args.dump_only and args.document_id is None:
        parser.error("--dump-only requires --document-id")
    args.name = args.name or (args.pdf.name if args.pdf else "")
    try:
        from document_dump import check_database, database_url, dump_document

        # Fail before registering a document or running expensive model calls.
        url = database_url()
        check_database(url)
        if not args.dump_only:
            run(args)
        destination = dump_document(args.document_id, url, RUNS_DIR)
        print(f"artifacts {destination}")
    except ImportError:
        print(
            "From run/: uv run --python 3.12 --env-file .env "
            "--with 'psycopg[binary]>=3.2' python native/run_document.py ...",
            file=sys.stderr,
        )
        sys.exit(1)
    except (RunError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

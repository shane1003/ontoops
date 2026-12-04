"""HTTP wrapper around the opendataloader-pdf JAR: POST a PDF, receive its ODL JSON."""

import subprocess
import tempfile
from http import HTTPStatus
from importlib.resources import as_file, files
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

CONVERT_TIMEOUT_SECONDS = 120  # a 20MB PDF converts in ~15s; 8x margin for slower hosts
JVM_MAX_HEAP = "1g"  # 512m converts a 20MB PDF; below that the JVM thrashes in GC or dies OOM
STDERR_TAIL_CHARS = 2000
JAR = files("opendataloader_pdf").joinpath("jar", "opendataloader-pdf-cli.jar")

app = FastAPI(title="ODL converter")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/parser-odl")
def parser_odl(file: UploadFile = File(...)) -> Response:
    with tempfile.TemporaryDirectory() as work, as_file(JAR) as jar:
        pdf = Path(work) / "input.pdf"
        pdf.write_bytes(file.file.read())
        out = Path(work) / "out"
        out.mkdir()
        command = [
            "java", f"-Xmx{JVM_MAX_HEAP}", "-Djava.awt.headless=true", "-jar", str(jar),
            str(pdf), "--output-dir", str(out), "--format", "json", "--quiet",
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=CONVERT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as error:
            raise HTTPException(HTTPStatus.GATEWAY_TIMEOUT, "PDF conversion timed out") from error
        except subprocess.CalledProcessError as error:
            detail = error.stderr.decode(errors="replace")[-STDERR_TAIL_CHARS:]
            raise HTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, f"PDF conversion failed: {detail}") from error
        produced = sorted(out.glob("*.json"))
        if not produced:
            raise HTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, "PDF conversion produced no JSON file")
        return Response(produced[0].read_bytes(), media_type="application/json")

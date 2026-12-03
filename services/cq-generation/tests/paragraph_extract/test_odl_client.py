from http import HTTPStatus

import httpx
import pytest

from paragraph_extract.config import ODL_CONVERT_PATH, ODL_MAX_PDF_BYTES
from paragraph_extract.errors import OdlConversionError
from paragraph_extract.odl_client import convert_pdf

PDF_BYTES = b"%PDF-1.7 fake"
ODL_JSON = {"kids": [{"type": "paragraph", "content": "본문"}]}


def transport_answering(response: httpx.Response) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: response)


class RecordingHandler:
    """Answers every request with the ODL JSON and keeps the requests it saw."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(HTTPStatus.OK, json=ODL_JSON)


def refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def test_convert_pdf_posts_pdf_as_multipart_file_field() -> None:
    handler = RecordingHandler()

    convert_pdf(PDF_BYTES, httpx.MockTransport(handler))

    request = handler.requests[0]
    assert request.method == "POST", f"method was {request.method}"
    assert request.url.path == ODL_CONVERT_PATH, f"path was {request.url.path}"
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data"), f"content-type was {content_type}"
    assert b'name="file"' in request.content, "multipart body has no `file` field"
    assert PDF_BYTES in request.content, "multipart body does not carry the PDF bytes"


def test_convert_pdf_returns_the_odl_json_object() -> None:
    transport = transport_answering(httpx.Response(HTTPStatus.OK, json=ODL_JSON))

    result = convert_pdf(PDF_BYTES, transport)

    assert result == ODL_JSON, f"got {result}"


def test_convert_pdf_rejects_pdf_over_size_limit() -> None:
    handler = RecordingHandler()
    oversized = b"0" * (ODL_MAX_PDF_BYTES + 1)

    with pytest.raises(OdlConversionError) as excinfo:
        convert_pdf(oversized, httpx.MockTransport(handler))

    assert str(ODL_MAX_PDF_BYTES + 1) in str(excinfo.value), f"message was {excinfo.value}"
    assert handler.requests == [], f"request was sent: {handler.requests}"


def test_convert_pdf_raises_on_error_status() -> None:
    transport = transport_answering(
        httpx.Response(HTTPStatus.INTERNAL_SERVER_ERROR, text="java failed")
    )

    with pytest.raises(
        OdlConversionError, match=str(HTTPStatus.INTERNAL_SERVER_ERROR.value)
    ) as excinfo:
        convert_pdf(PDF_BYTES, transport)

    assert "java failed" in str(excinfo.value), f"message was {excinfo.value}"


def test_convert_pdf_raises_on_gateway_timeout() -> None:
    transport = transport_answering(httpx.Response(HTTPStatus.GATEWAY_TIMEOUT))

    with pytest.raises(OdlConversionError) as excinfo:
        convert_pdf(PDF_BYTES, transport)

    status = str(HTTPStatus.GATEWAY_TIMEOUT.value)
    assert status in str(excinfo.value), f"message {excinfo.value} lacks {status}"


def test_convert_pdf_wraps_transport_failure() -> None:
    with pytest.raises(OdlConversionError) as excinfo:
        convert_pdf(PDF_BYTES, httpx.MockTransport(refuse_connection))

    assert isinstance(excinfo.value.__cause__, httpx.ConnectError), (
        f"cause was {excinfo.value.__cause__!r}"
    )


def test_convert_pdf_raises_on_non_json_body() -> None:
    transport = transport_answering(httpx.Response(HTTPStatus.OK, text="<html>"))

    with pytest.raises(OdlConversionError, match="not JSON"):
        convert_pdf(PDF_BYTES, transport)


def test_convert_pdf_raises_on_non_utf8_body() -> None:
    transport = transport_answering(httpx.Response(HTTPStatus.OK, content=b"%PDF-\xe2\x28\xa1"))

    with pytest.raises(OdlConversionError, match="not JSON"):
        convert_pdf(PDF_BYTES, transport)


def test_convert_pdf_raises_on_json_that_is_not_an_object() -> None:
    transport = transport_answering(httpx.Response(HTTPStatus.OK, json=[ODL_JSON]))

    with pytest.raises(OdlConversionError, match="not a JSON object"):
        convert_pdf(PDF_BYTES, transport)

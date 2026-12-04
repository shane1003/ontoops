import json
from typing import Any

import httpx

from paragraph_extract.config import (
    ODL_CONVERT_PATH,
    ODL_MAX_PDF_BYTES,
    ODL_REQUEST_TIMEOUT_SECONDS,
    ODL_UPLOAD_FILENAME,
    get_settings,
)
from paragraph_extract.errors import OdlConversionError


def convert_pdf(pdf_bytes: bytes, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """Converts a PDF to ODL JSON through the ODL container.

    Raises:
        OdlConversionError: when the PDF is over ODL_MAX_PDF_BYTES, the request fails, or
            the response is not a JSON object.
    """
    if len(pdf_bytes) > ODL_MAX_PDF_BYTES:
        raise OdlConversionError(
            f"PDF is {len(pdf_bytes)} bytes, over the ODL limit of {ODL_MAX_PDF_BYTES} bytes"
        )
    settings = get_settings()
    with httpx.Client(
        base_url=settings.odl_base_url, transport=transport, timeout=ODL_REQUEST_TIMEOUT_SECONDS
    ) as client:
        try:
            response = client.post(
                ODL_CONVERT_PATH,
                files={"file": (ODL_UPLOAD_FILENAME, pdf_bytes, "application/pdf")},
            )
        except httpx.HTTPError as error:
            raise OdlConversionError(f"ODL request failed: {error}") from error
    if response.is_error:
        raise OdlConversionError(f"ODL returned HTTP {response.status_code}: {response.text}")
    try:
        parsed = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise OdlConversionError("ODL response body is not JSON") from error
    if not isinstance(parsed, dict):
        raise OdlConversionError("ODL response is not a JSON object")
    return parsed

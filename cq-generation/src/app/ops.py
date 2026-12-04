from importlib.metadata import version

from fastapi import APIRouter
from fastapi.responses import JSONResponse

PACKAGE_NAME = "cq-generation"
PACKAGE_VERSION = version(PACKAGE_NAME)
router = APIRouter(tags=["ops"])


class HealthResponse(JSONResponse):
    """JSON in the media type of the IETF draft Health Check Response Format for HTTP APIs."""

    media_type = "application/health+json"


@router.get(
    "/health", response_class=HealthResponse, summary="Report that the process serves requests"
)
def health() -> dict[str, str]:
    """Answers in the IETF health-check format without touching the database or any model."""
    return {"status": "pass", "version": PACKAGE_VERSION}


@router.get("/info", summary="Report the package name and version")
def info() -> dict[str, str]:
    """Reads both from the installed package metadata."""
    return {"name": PACKAGE_NAME, "version": PACKAGE_VERSION}

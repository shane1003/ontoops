from http import HTTPStatus

import openai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_core.exceptions import ModelError, ModelInvalidRequestError, ModelTimeoutError

from app import ops
from app.api.routes import indexing
from app.errors import NotFoundError, StageFailedError, StageOrderError
from app.services import Services, default_services
from conceptualizer.errors import ConceptualizerError
from terminologizer.errors import TerminologizerError

ERROR_STATUS: dict[type[Exception], HTTPStatus] = {
    NotFoundError: HTTPStatus.NOT_FOUND,
    StageOrderError: HTTPStatus.CONFLICT,
    StageFailedError: HTTPStatus.BAD_GATEWAY,
    TerminologizerError: HTTPStatus.BAD_GATEWAY,
    ConceptualizerError: HTTPStatus.BAD_GATEWAY,
    ModelTimeoutError: HTTPStatus.GATEWAY_TIMEOUT,
    # The model server refused what was sent, which another call would send again.
    ModelInvalidRequestError: HTTPStatus.BAD_GATEWAY,
    ModelError: HTTPStatus.SERVICE_UNAVAILABLE,
    # The embedding client, and the chat client for a status it does not classify, raise openai
    # errors unwrapped.
    openai.APITimeoutError: HTTPStatus.GATEWAY_TIMEOUT,
    openai.BadRequestError: HTTPStatus.BAD_GATEWAY,
    openai.APIError: HTTPStatus.SERVICE_UNAVAILABLE,
}


def error_response(_request: Request, error: Exception) -> JSONResponse:
    """Maps a stage error to its HTTP status and a JSON detail message.

    Note:
        The nearest registered class in the error's MRO decides, so a subclass may map to another
        status than its base whatever the order of ERROR_STATUS.
    """
    status = next(ERROR_STATUS[kind] for kind in type(error).__mro__ if kind in ERROR_STATUS)
    return JSONResponse(status_code=status, content={"detail": str(error)})


def create_app(services: Services | None = None) -> FastAPI:
    """Builds the OntoAgent API.

    Args:
        services: None wires them from settings.
    """
    app = FastAPI(
        title="OntoAgent",
        version=ops.PACKAGE_VERSION,
        description=(
            "Turns a document's paragraphs and competency questions into triples, concepts and a "
            "drafted TBox and ABox. Every stage is idempotent and runs in order; a rerun resumes "
            "from the rows already stored."
        ),
        openapi_tags=[
            {"name": "indexing", "description": "Pipeline stages, in the order they run."},
            {"name": "ops", "description": "Health and version, outside the versioned API."},
        ],
    )
    app.state.services = services or default_services()
    for kind in ERROR_STATUS:
        app.add_exception_handler(kind, error_response)
    app.include_router(indexing.router, prefix="/api/v1")
    app.include_router(ops.router)
    return app

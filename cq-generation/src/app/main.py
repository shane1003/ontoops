from http import HTTPStatus

import openai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_core.exceptions import ModelError, ModelInvalidRequestError, ModelTimeoutError

from app import ops
from app.api.routes import indexing, review
from app.errors import EmptyUploadError, NotFoundError, StageFailedError
from app.services import Services, default_services
from cq_generator.errors import CQGeneratorError
from paragraph_extract.errors import NoTextBlocksError, ParagraphExtractError

ERROR_STATUS: dict[type[Exception], HTTPStatus] = {
    NotFoundError: HTTPStatus.NOT_FOUND,
    EmptyUploadError: HTTPStatus.UNPROCESSABLE_ENTITY,
    NoTextBlocksError: HTTPStatus.UNPROCESSABLE_ENTITY,
    StageFailedError: HTTPStatus.BAD_GATEWAY,
    CQGeneratorError: HTTPStatus.BAD_GATEWAY,
    ParagraphExtractError: HTTPStatus.BAD_GATEWAY,
    ModelTimeoutError: HTTPStatus.GATEWAY_TIMEOUT,
    # The model server refused what was sent, which another call would send again.
    ModelInvalidRequestError: HTTPStatus.BAD_GATEWAY,
    ModelError: HTTPStatus.SERVICE_UNAVAILABLE,
    # The chat client raises an openai error unwrapped when it does not classify its status.
    openai.APITimeoutError: HTTPStatus.GATEWAY_TIMEOUT,
    openai.BadRequestError: HTTPStatus.BAD_GATEWAY,
    openai.APIError: HTTPStatus.SERVICE_UNAVAILABLE,
}


def error_response(_request: Request, error: Exception) -> JSONResponse:
    """Maps a stage error to its HTTP status and a JSON detail message.

    Note:
        The nearest registered class in the error's MRO decides, so NoTextBlocksError maps to 422
        while its base ParagraphExtractError maps to 502 whatever the order of ERROR_STATUS.
    """
    status = next(ERROR_STATUS[kind] for kind in type(error).__mro__ if kind in ERROR_STATUS)
    return JSONResponse(status_code=status, content={"detail": str(error)})


def create_app(services: Services | None = None) -> FastAPI:
    """Builds the API: one endpoint per workflow stage plus the review endpoints.

    Args:
        services: None wires them from settings.
    """
    app = FastAPI(
        title="CQ Generator",
        version=ops.PACKAGE_VERSION,
        description=(
            "Registers a PDF, extracts its paragraphs and generates, checks and promotes "
            "competency questions. Every stage is idempotent and runs in order; a rerun resumes "
            "from the rows already stored."
        ),
        openapi_tags=[
            {"name": "indexing", "description": "Pipeline stages, in the order they run."},
            {"name": "review", "description": "Human review of the drafts between the stages."},
            {"name": "ops", "description": "Health and version, outside the versioned API."},
        ],
    )
    app.state.services = services or default_services()
    for kind in ERROR_STATUS:
        app.add_exception_handler(kind, error_response)
    app.include_router(indexing.router, prefix="/api/v1")
    app.include_router(review.router, prefix="/api/v1")
    app.include_router(ops.router)
    return app

class AppError(Exception):
    """Base error of the app package."""


class NotFoundError(AppError):
    """The document has no paragraphs to map."""


class StageOrderError(AppError):
    """An earlier stage of the document still has work left."""


class StageFailedError(AppError):
    """Too many of a stage's model calls failed, so the pipeline must stop and look."""

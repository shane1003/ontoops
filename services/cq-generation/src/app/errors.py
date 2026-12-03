class AppError(Exception):
    """Base error of the app package."""


class NotFoundError(AppError):
    """A document or a row the stage needs does not exist."""


class EmptyUploadError(AppError):
    """The uploaded PDF has no bytes."""


class StageFailedError(AppError):
    """Too many of a stage's model calls failed, so the pipeline must stop and look."""

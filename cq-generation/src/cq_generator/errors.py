class CQGeneratorError(Exception):
    """Base error of the cq_generator package."""


class CQLLMError(CQGeneratorError):
    """An LLM call returned no parseable structured object."""

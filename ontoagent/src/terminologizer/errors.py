class TerminologizerError(Exception):
    """Base error of the terminologizer package."""


class TripleMapLLMError(TerminologizerError):
    """The mapping call returned no parseable triples object."""


class GroundedCheckLLMError(TerminologizerError):
    """The grounded check returned no parseable verdict."""

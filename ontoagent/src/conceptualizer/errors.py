class ConceptualizerError(Exception):
    """Base error of the conceptualizer package."""


class SelectionLLMError(ConceptualizerError):
    """A support judgement call (select, answer or judge) returned no parseable object."""


class NameChoiceLLMError(ConceptualizerError):
    """The name choice call returned no parseable object."""


class DefinitionLLMError(ConceptualizerError):
    """The define call returned no parseable object."""


class LexiconLLMError(ConceptualizerError):
    """The word list call returned no parseable object."""


class EmbeddingCountError(ConceptualizerError):
    """The embedding model returned a different number of vectors than it was given texts."""


class KindLLMError(ConceptualizerError):
    """The kind label call returned no parseable object or did not label each triple once."""


class ClusterKindLLMError(ConceptualizerError):
    """The cluster kind call returned no parseable object."""

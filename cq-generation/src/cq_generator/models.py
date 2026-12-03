import unicodedata

from pydantic import BaseModel, field_validator

from llm.text import Text, TextOrNone

# Dashes, the soft hyphen and quotes that survive NFKC, mapped to ASCII.
_SUBSTITUTIONS = str.maketrans(
    {
        "‐": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "­": "",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)


def normalize_text(value: object) -> object:
    """Keeps one question one string across character variants; non-strings pass through."""
    if not isinstance(value, str):
        return value
    return unicodedata.normalize("NFKC", value).translate(_SUBSTITUTIONS)


class QAPair(BaseModel):
    question: str
    answer: str

    @field_validator("question", "answer", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class SourceParagraph(BaseModel):
    heading_path: list[str]
    text: str


class GeneratedPair(BaseModel):
    question: Text
    answer: Text

    @field_validator("question", "answer", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class GeneratedCQs(BaseModel):
    questions: list[GeneratedPair]


class CheckVerdict(BaseModel):
    defective: bool
    reason: TextOrNone = None

    @field_validator("reason", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class Rephrased(BaseModel):
    question: TextOrNone
    answer: TextOrNone

    @field_validator("question", "answer", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class SplitPair(BaseModel):
    question: Text
    # None when the original answer does not hold the fact the question asks for.
    answer: TextOrNone

    @field_validator("question", "answer", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class SplitCQs(BaseModel):
    questions: list[SplitPair]


class ReanswerResult(BaseModel):
    answer: Text

    @field_validator("answer", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_text(value)


class RephraseRequest(BaseModel):
    pair: QAPair
    reason: str
    paragraph_text: str


class FeedbackRequest(BaseModel):
    pair: QAPair
    feedback: str
    paragraph_text: str

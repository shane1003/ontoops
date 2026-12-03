from pydantic import BaseModel

from llm.text import Text, TextOrNone


class SourceParagraph(BaseModel):
    heading_path: list[str]
    text: str


class Triple(BaseModel):
    subject: Text
    predicate: Text
    object: Text
    annotation: TextOrNone = None


class Triples(BaseModel):
    triples: list[Triple]
    unmapped: list[Text] = []


class GroundingRequest(BaseModel):
    paragraph: SourceParagraph
    triple: Triple


class GroundedVerdict(BaseModel):
    grounded: bool
    reason: Text

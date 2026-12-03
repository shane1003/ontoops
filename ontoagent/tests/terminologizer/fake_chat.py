import threading
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, Field, PrivateAttr

from llm.prompt import render_sections
from terminologizer.models import GroundedVerdict, Triple, Triples

BE_KEY_OUTPUT = '{"triples": [{"subject": "success in fixing enemy", "be": "accomplished"}]}'
BE_KEY_SUBJECT = "success in fixing enemy"
ACCEPT_OUTPUT = GroundedVerdict(
    grounded=True, reason="The paragraph says the security zone is a geographical area."
).model_dump_json()
REJECT_OUTPUT = GroundedVerdict(
    grounded=False, reason="The paragraph says the main battle area extends from the FEBA."
).model_dump_json()
NO_VERDICT_OUTPUT = '{"supported": true, "reason": "security zone is a geographical area"}'
NO_VERDICT_REASON = "security zone is a geographical area"
COVERING_TEXT = "1-13. The covering force must protect the main body during the defense."
PARAGRAPH_NUMBER = "1-13."
COVERING_FORCE = Triple(
    subject="covering force",
    predicate="protect",
    object="main body",
    annotation="must during the defense",
)
REFERENCES_TEXT = (
    "FM 3-90. Tactics. 1 May 2023. "
    "ATP 2-01.3. Intelligence Preparation of the Battlefield. 1 March 2019."
)
REFERENCE_SPANS: tuple[str, ...] = (
    "FM 3-90. Tactics. 1 May 2023.",
    "ATP 2-01.3. Intelligence Preparation of the Battlefield. 1 March 2019.",
)


class RecordedCall(BaseModel):
    system: str
    human: str
    max_tokens: int | None


class ParagraphChat(GenericFakeChatModel):
    """Answers each mapping call with raw model text queued under the paragraph it carries.

    Notes:
        The text streams in GenericFakeChatModel's whitespace-split chunks. streamed keeps every
        chunk a caller read and closed counts the streams a caller closed before their end.
    """

    scripts: dict[str, list[str | Exception]]
    calls: list[RecordedCall] = Field(default_factory=list)
    streamed: list[str] = Field(default_factory=list)
    closed: int = 0
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = AIMessage(content=self.answer(messages, **kwargs))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        try:
            for chunk in super()._stream(messages, stop, run_manager, **kwargs):
                self.streamed.append(chunk.text)
                yield chunk
        except GeneratorExit:
            self.closed += 1
            raise

    def matches(self, human: str, key: str) -> bool:
        return human.startswith(f"PARAGRAPH\n{key}\n---\n")

    def answer(self, messages: Any, **kwargs: Any) -> str:
        human = str(messages[-1].content)
        key = next(key for key in self.scripts if self.matches(human, key))
        with self._lock:
            self.calls.append(
                RecordedCall(
                    system=str(messages[0].content),
                    human=human,
                    max_tokens=kwargs.get("max_tokens"),
                )
            )
            response = self.scripts[key].pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def calls_for(self, key: str) -> list[RecordedCall]:
        return [call for call in self.calls if self.matches(call.human, key)]

    def exhausted(self) -> bool:
        return all(not queue for queue in self.scripts.values())


class TripleChat(ParagraphChat):
    """Answers each grounded check with raw model text queued under the triple it carries.

    Notes:
        One paragraph has several triples checked at once, so the key is the triple, which
        ends the message, not the paragraph, which starts it.
    """

    def matches(self, human: str, key: str) -> bool:
        return human.endswith(f"\n---\n{key}")


def paragraph_chat(scripts: dict[str, list[str | Exception]]) -> ParagraphChat:
    return ParagraphChat(messages=iter([]), scripts=scripts)


def triple_chat(scripts: dict[str, list[str | Exception]]) -> TripleChat:
    """Scripts are keyed by triple_key of the triple each check carries."""
    return TripleChat(messages=iter([]), scripts=scripts)


def triple_key(triple: Triple) -> str:
    """The closing part of a grounded check message for this triple."""
    return render_sections(
        {"SUBJECT": triple.subject, "PREDICATE": triple.predicate, "OBJECT": triple.object}
    )


def triples_json(*triples: Triple, unmapped: tuple[str, ...] = ()) -> str:
    """Model text for a well-formed response holding the given triples and unmapped spans."""
    return Triples(triples=list(triples), unmapped=list(unmapped)).model_dump_json()

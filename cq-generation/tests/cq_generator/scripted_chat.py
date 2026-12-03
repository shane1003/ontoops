import json
import threading
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, Field, PrivateAttr

from cq_generator.config import PROMPTS
from cq_generator.models import (
    CheckVerdict,
    GeneratedCQs,
    GeneratedPair,
    QAPair,
    SplitCQs,
    SplitPair,
)


class RecordedCall(BaseModel):
    operation: str
    human: str
    max_tokens: int | None


def as_text(response: object) -> str:
    """The model text for a scripted answer: a model or dict as JSON, a string as it is."""
    if isinstance(response, BaseModel):
        return response.model_dump_json()
    return response if isinstance(response, str) else json.dumps(response)


class ScriptedChat(GenericFakeChatModel):
    """Answers each structured call from the queue of the operation whose system prompt it got.

    Notes:
        The answer streams as JSON text in GenericFakeChatModel's whitespace-split chunks.
        streamed keeps every chunk a caller read and closed counts the streams a caller closed
        before their end.
    """

    scripts: dict[str, list[Any]]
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
        message = AIMessage(content=as_text(self.answer(messages, **kwargs)))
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

    def answer(self, messages: Any, **kwargs: Any) -> object:
        operation = next(
            name for name in self.scripts if PROMPTS.system(name) == messages[0].content
        )
        with self._lock:
            self.calls.append(
                RecordedCall(
                    operation=operation,
                    human=str(messages[-1].content),
                    max_tokens=kwargs.get("max_tokens"),
                )
            )
            response = self.scripts[operation].pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def calls_of(self, operation: str) -> list[RecordedCall]:
        return [call for call in self.calls if call.operation == operation]

    def exhausted(self) -> bool:
        return all(not queue for queue in self.scripts.values())


def scripted_chat(**scripts: list[Any]) -> ScriptedChat:
    return ScriptedChat(messages=iter([]), scripts=dict(scripts))


def passes() -> CheckVerdict:
    return CheckVerdict(defective=False)


def fails(reason: str) -> CheckVerdict:
    return CheckVerdict(defective=True, reason=reason)


def generated(*pairs: QAPair) -> GeneratedCQs:
    """Builds the generate answer that lists the pairs."""
    return GeneratedCQs(
        questions=[GeneratedPair(question=pair.question, answer=pair.answer) for pair in pairs]
    )


def split_into(*pairs: QAPair) -> SplitCQs:
    """Builds the split answer that lists the pairs; an empty answer is written as null."""
    return SplitCQs(
        questions=[SplitPair(question=pair.question, answer=pair.answer or None) for pair in pairs]
    )

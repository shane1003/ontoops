import json
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field


def as_text(response: object) -> str:
    """The model text for a queued answer: a model or dict as JSON, a string as it is."""
    if isinstance(response, BaseModel):
        return response.model_dump_json()
    return response if isinstance(response, str) else json.dumps(response)


class FakeStructuredChat(GenericFakeChatModel):
    """Answers each call with the next queued response and records what each call received.

    Notes:
        A queued model or dict reaches the caller as JSON text, streamed or not.
    """

    responses: list[Any]
    received: list[list[BaseMessage]] = Field(default_factory=list)
    call_options: list[dict[str, Any]] = Field(default_factory=list)

    def answer(self, messages: Any, **kwargs: Any) -> Any:
        self.received.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.call_options.append(kwargs)
        message = AIMessage(content=as_text(self.answer(messages)))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def human_prompt(self, call: int) -> str:
        return next(
            str(message.content)
            for message in self.received[call]
            if isinstance(message, HumanMessage)
        )

    def system_prompt(self, call: int) -> str:
        return str(self.received[call][0].content)

    def assistant_prefix(self, call: int) -> str:
        return str(self.received[call][-1].content)


def fake_chat(*responses: Any) -> FakeStructuredChat:
    return FakeStructuredChat(messages=iter([]), responses=list(responses))

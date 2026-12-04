import pytest
from langfuse.langchain import CallbackHandler
from pydantic import SecretStr

from llm.client import LlmConfigError, build_chat_model
from llm.config import Settings

ENDPOINT = "http://litellm.test/v1"
MODEL = "gemma-4-31b-it"


def endpoint_settings() -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        llm_base_url=ENDPOINT,
        llm_api_key=SecretStr("key"),
        llm_model=MODEL,
    )


def test_build_chat_model_points_at_the_configured_endpoint() -> None:
    chat = build_chat_model(endpoint_settings())
    assert chat.model_name == MODEL, f"model_name is {chat.model_name}"
    assert chat.openai_api_base == ENDPOINT, f"openai_api_base is {chat.openai_api_base}"
    sampling = (chat.temperature, chat.max_retries, chat.stream_usage)
    assert sampling == (0, 2, True), f"temperature, max_retries, stream_usage are {sampling}"


def test_build_chat_model_traces_to_langfuse() -> None:
    chat = build_chat_model(endpoint_settings())
    assert isinstance(chat.callbacks, list), f"callbacks is {chat.callbacks!r}"
    assert any(isinstance(item, CallbackHandler) for item in chat.callbacks), (
        "no Langfuse CallbackHandler among the chat callbacks"
    )


def test_build_chat_model_rejects_langfuse_key_without_host() -> None:
    settings = Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        langfuse_public_key="pk",
        langfuse_host="",
    )
    with pytest.raises(LlmConfigError, match="LANGFUSE_HOST"):
        build_chat_model(settings)

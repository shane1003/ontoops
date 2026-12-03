import pytest
from langfuse.langchain import CallbackHandler
from pydantic import SecretStr

from llm.client import LlmConfigError, build_chat_model, build_embedding_model
from llm.config import EmbeddingSettings, Settings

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


def embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        llm_base_url=ENDPOINT,
        llm_api_key=SecretStr("key"),
        embed_model="multilingual-e5-large-instruct",
    )


def test_build_embedding_model_points_at_the_configured_endpoint() -> None:
    embedder = build_embedding_model(embedding_settings())
    assert embedder.model == "multilingual-e5-large-instruct", f"model is {embedder.model}"
    assert embedder.openai_api_base == ENDPOINT, f"openai_api_base is {embedder.openai_api_base}"
    assert (embedder.max_retries,) == (2,), f"max_retries is {embedder.max_retries}"


def test_build_embedding_model_sends_at_most_one_batch_size_per_request() -> None:
    embedder = build_embedding_model(embedding_settings())
    assert (embedder.chunk_size,) == (32,), f"chunk_size is {embedder.chunk_size}"


def test_build_embedding_model_sends_words_as_text() -> None:
    embedder = build_embedding_model(embedding_settings())
    assert embedder.check_embedding_ctx_length is False, (
        f"check_embedding_ctx_length is {embedder.check_embedding_ctx_length}"
    )

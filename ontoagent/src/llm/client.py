from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from llm.config import (
    EMBED_BATCH_SIZE,
    EMBED_MAX_RETRIES,
    EMBED_REQUEST_TIMEOUT_SECONDS,
    LLM_MAX_RETRIES,
    LLM_REQUEST_TIMEOUT_SECONDS,
    LLM_TEMPERATURE,
    EmbeddingSettings,
    Settings,
)


class LlmConfigError(Exception):
    """Langfuse keys are set but no host, so traces would leave the closed network."""


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """Builds the Langfuse-traced chat model for the LiteLLM endpoint.

    Raises:
        LlmConfigError: when a Langfuse public key is set without LANGFUSE_HOST.

    Note:
        The SDK client is the only retry of network errors, timeouts and 5xx.
    """
    if settings.langfuse_public_key and not settings.langfuse_host:
        raise LlmConfigError(
            "LANGFUSE_HOST is required when LANGFUSE_PUBLIC_KEY is set; "
            "an empty host falls back to cloud.langfuse.com"
        )
    # Explicit keys: values from `.env` never reach os.environ for Langfuse's own fallback.
    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_host,
    )
    handler = CallbackHandler(public_key=settings.langfuse_public_key)
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        stream_usage=True,
        callbacks=[handler],
    )


def build_embedding_model(settings: EmbeddingSettings) -> OpenAIEmbeddings:
    """Builds the embedding client for the same OpenAI-compatible endpoint as the chat model.

    Note:
        The length check is off because it tokenizes with tiktoken and sends token ids, which the
        served model does not accept; words are short, so no input needs splitting.
    """
    return OpenAIEmbeddings(
        model=settings.embed_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=EMBED_REQUEST_TIMEOUT_SECONDS,
        max_retries=EMBED_MAX_RETRIES,
        chunk_size=EMBED_BATCH_SIZE,
        check_embedding_ctx_length=False,
    )

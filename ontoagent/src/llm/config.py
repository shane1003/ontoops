from functools import cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Same inputs must give the same answers so reruns are comparable.
LLM_TEMPERATURE = 0.0
# A ~5k-token call took ~20s on the same serving (2026-11-03); 120s is about 6x that.
LLM_REQUEST_TIMEOUT_SECONDS = 120.0
# Pins the SDK default; the SDK is the only retry of network errors, timeouts and 5xx.
LLM_MAX_RETRIES = 2
# At temperature 0 a third answer would most likely repeat the second; the second attempt catches
# an answer the server sampled differently (3 of 16 identical concurrent calls split a paragraph
# boundary differently, 2026-11-05).
LLM_FORMAT_ATTEMPTS = 2


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "http://localhost:4000/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gemma-4-31b-it"
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = ""


@cache
def get_settings() -> Settings:
    return Settings()


# The embedding server rejects a request holding more inputs than this.
EMBED_BATCH_SIZE = 32
EMBED_REQUEST_TIMEOUT_SECONDS = 60.0
# Pins the SDK default; this layer is the only retry.
EMBED_MAX_RETRIES = 2


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "http://localhost:4000/v1"
    llm_api_key: SecretStr = SecretStr("")
    embed_model: str = "google/embeddinggemma-300m"


@cache
def get_embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings()

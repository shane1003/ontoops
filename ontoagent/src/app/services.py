from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import AppSettings, get_app_settings
from app.store import Store
from llm.client import build_chat_model, build_embedding_model
from llm.config import get_embedding_settings, get_settings


@dataclass(frozen=True)
class Services:
    store: Store
    chat: BaseChatModel
    embedder: Embeddings
    settings: AppSettings = field(default_factory=get_app_settings)


def default_services() -> Services:
    """Wires the PostgreSQL store, the chat model and the embedding model from settings."""
    return Services(
        store=Store(conninfo=get_app_settings().database_url),
        chat=build_chat_model(get_settings()),
        embedder=build_embedding_model(get_embedding_settings()),
    )

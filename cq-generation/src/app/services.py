from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from app.config import get_app_settings
from app.store import Store
from llm.client import build_chat_model
from llm.config import get_settings
from paragraph_extract import Paragraph, extract


@dataclass(frozen=True)
class Services:
    store: Store
    chat: BaseChatModel
    extractor: Callable[[bytes], list[Paragraph]]


def default_services() -> Services:
    """Wires the PostgreSQL store, the CQ model and the paragraph extractor from settings."""
    return Services(
        store=Store(conninfo=get_app_settings().database_url),
        chat=build_chat_model(get_settings()),
        extractor=extract,
    )

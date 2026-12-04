"""Runs register, paragraph extraction, generation and refinement for one PDF and prints counts."""

import argparse
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from app.config import get_app_settings
from app.ledger import dropped_reviews, final_drafts
from app.models import DocumentUpload
from app.schema import create_schema
from app.services import Services
from app.stages import (
    extract_paragraphs,
    generate_drafts,
    load_ledger,
    refine_drafts,
    register_document,
)
from app.store import Store
from llm.client import build_chat_model
from llm.config import get_settings
from paragraph_extract import extract


class CallCounter(BaseCallbackHandler):
    """Counts chat-model calls made by the CQ stages."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self.calls += 1


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    pdf: Path = parser.parse_args().pdf

    store = Store(conninfo=get_app_settings().database_url)
    create_schema(store.conninfo)
    counter = CallCounter()
    chat = build_chat_model(get_settings())
    chat.callbacks = [*(chat.callbacks if isinstance(chat.callbacks, list) else []), counter]
    services = Services(store=store, chat=chat, extractor=extract)

    started = time.perf_counter()
    created = register_document(DocumentUpload(name=pdf.name, pdf=pdf.read_bytes()), services)
    document_id = created.document_id
    extracted = extract_paragraphs(document_id, services)
    extracted_at = time.perf_counter()
    generated = generate_drafts(document_id, services)
    generated_at, generate_calls = time.perf_counter(), counter.calls
    refined = refine_drafts(document_id, services)
    refined_at = time.perf_counter()

    index = load_ledger(document_id, store)
    verdicts = Counter((review.reviewer, review.action) for review in index.reviews_by_id.values())
    print(f"document_id={document_id}")
    print(f"paragraphs={extracted.paragraphs} generated_drafts={generated.drafts}")
    for (reviewer, action), count in sorted(verdicts.items()):
        print(f"{reviewer}\t{action}\t{count}")
    print(
        f"children={refined.children} dropped={len(dropped_reviews(index))} "
        f"final_drafts={len(final_drafts(index))} llm_calls={counter.calls}"
    )
    print(
        f"extract_s={extracted_at - started:.1f} "
        f"generate_s={generated_at - extracted_at:.1f} generate_calls={generate_calls} "
        f"refine_s={refined_at - generated_at:.1f} refine_calls={counter.calls - generate_calls}"
    )


if __name__ == "__main__":
    main()

"""Prints the heading outline that parsing and heading identification produce for one PDF."""

import argparse
import logging
import time
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from llm.client import build_chat_model
from llm.config import get_settings
from paragraph_extract.blocks import flatten_blocks
from paragraph_extract.headings import identify_headings, select_candidates
from paragraph_extract.odl_client import convert_pdf


class CallCounter(BaseCallbackHandler):
    """Counts chat-model calls; each heading window makes exactly one."""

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
    settings = get_settings()

    started = time.perf_counter()
    blocks = flatten_blocks(convert_pdf(pdf.read_bytes()))
    parsed = time.perf_counter()

    counter = CallCounter()
    chat = build_chat_model(settings)
    chat.callbacks = [*(chat.callbacks if isinstance(chat.callbacks, list) else []), counter]
    headings = identify_headings(blocks, chat)
    finished = time.perf_counter()

    for heading in headings:
        page = blocks[heading.begin_id].page
        indent = "  " * heading.depth
        print(
            f"{heading.begin_id}-{heading.end_id}\tp{page}\t{heading.depth}\t{indent}{heading.title}"
        )
    print(
        f"blocks={len(blocks)} "
        f"candidates={len(select_candidates(blocks))} headings={len(headings)} "
        f"windows={counter.calls} llm_calls={counter.calls} "
        f"parse_s={parsed - started:.1f} heading_s={finished - parsed:.1f}"
    )


if __name__ == "__main__":
    main()

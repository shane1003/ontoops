"""Groups the blocks of each section into paragraphs with an LLM and reports what happened."""

import argparse
import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from llm.client import build_chat_model
from llm.config import get_settings
from paragraph_extract.blocks import Block, flatten_blocks
from paragraph_extract.config import (
    PARAGRAPH_FORMAT_PATH,
    PARAGRAPH_INSTRUCTIONS_PATH,
)
from paragraph_extract.headings import Heading
from paragraph_extract.sections import SectionedBlock, assign_sections

logger = logging.getLogger(__name__)

HEADING_LINE = re.compile(r"^(\d+)-(\d+)\t[^\t]*\t(\d+)\t(.*)$")
# Word's Symbol-font bullets sit in the private-use area; the others are ordinary bullets.
BULLET_START = re.compile(r"^[-●■▪○•]")
RUN_NAME = "paragraph_window"
NO_PATH_LABEL = "(none)"
# vLLM continues the last assistant message instead of opening a new turn.
CONTINUE_FINAL_MESSAGE = {"continue_final_message": True, "add_generation_prompt": False}
KEY_SETS = {
    "baseline": frozenset(),
    "gap": frozenset({"gap"}),
    "gap-indent": frozenset({"gap", "indent"}),
    "gap-indent-bold": frozenset({"gap", "indent", "bold"}),
    "tsv": frozenset({"tsv"}),
}
OVER_MERGE_BLOCKS = 20
GAP_DIGITS = 2
X1_DIGITS = 1
PREFIX_START = '{"paragraphs": [['
# A restarted answer may be compact or pretty-printed, so the prefix's spacing cannot be relied on.
ANSWER_START = re.compile(r'\{\s*"paragraphs"')
UNPARSEABLE = "unparseable response"
SECONDS_DIGITS = 2


class GroupedBlocks(BaseModel):
    paragraphs: list[list[int]]
    skipped: list[int]


class Group(BaseModel):
    """A paragraph under construction."""

    ids: list[int]
    pages: list[int]
    text: str
    blocks: list[Block]


class Section(BaseModel):
    path: list[str]
    blocks: list[Block]


class Window(BaseModel):
    path: list[str]
    carried: Group | None
    chunk: list[Block]


class WindowRecord(BaseModel):
    path: list[str]
    shown_ids: list[int]
    prompt: str
    prefix: str
    completion: str
    response: dict[str, list] | None
    errors: list[str]
    seconds: float


class WindowOutcome(BaseModel):
    groups: list[Group]
    skipped: list[Block]
    record: WindowRecord


class SectionResult(BaseModel):
    path: list[str]
    groups: list[Group]
    skipped: list[Block]
    windows: list[WindowRecord]


def parse_headings(path: Path) -> list[Heading]:
    headings: list[Heading] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING_LINE.match(line)
        if match is None:
            continue
        begin_id, end_id, depth, title = match.groups()
        headings.append(
            Heading(
                begin_id=int(begin_id), end_id=int(end_id), depth=int(depth), title=title.strip()
            )
        )
    return headings


def section_runs(sectioned: list[SectionedBlock]) -> list[Section]:
    sections: list[Section] = []
    for item in sectioned:
        if sections and sections[-1].path == item.heading_path:
            sections[-1].blocks.append(item.block)
            continue
        sections.append(Section(path=item.heading_path, blocks=[item.block]))
    return sections


def new_group(block: Block) -> Group:
    return Group(ids=[block.id], pages=[block.page], text=block.text, blocks=[block])


def add_block(group: Group, block: Block) -> None:
    if BULLET_START.match(block.text):
        separator = "\n"
    elif group.text[-1].isascii() or block.text[0].isascii():
        separator = " "
    else:
        separator = ""
    group.text = f"{group.text}{separator}{block.text}"
    group.ids.append(block.id)
    if block.page not in group.pages:
        group.pages.append(block.page)
    group.blocks.append(block)


class RowExtras(BaseModel):
    gap: float | None
    indent: int
    bold: bool


def derive_extras(blocks: list[Block]) -> dict[int, RowExtras]:
    """Computes gap, indent and bold over every flattened block, headings included."""
    page_left: dict[int, float] = {}
    for block in blocks:
        page_left[block.page] = min(block.x0, page_left.get(block.page, block.x0))
    extras: dict[int, RowExtras] = {}
    previous: Block | None = None
    for block in blocks:
        same_page = previous is not None and previous.page == block.page
        gap = None
        if previous is not None and same_page and block.font_size:
            gap = round((previous.y0 - block.y1) / block.font_size, GAP_DIGITS)
        bold = "bold" in (block.font or "").lower() or block.type == "heading"
        extras[block.id] = RowExtras(
            gap=gap, indent=round(block.x0 - page_left[block.page]), bold=bold
        )
        previous = block
    return extras


def render_row(block: Block, extra: RowExtras, keys: frozenset[str]) -> str:
    if "tsv" in keys:
        return (
            f"{block.id}\tp{block.page}\tx0={block.x0:.0f}\tx1={block.x1:.0f}\t"
            f"fs={block.font_size}\t{block.text.replace(chr(10), ' ')}"
        )
    row: dict[str, object] = {"id": block.id, "type": block.type, "page": block.page}
    if "gap" in keys:
        row["gap"] = extra.gap
    if "bold" in keys:
        row["bold"] = extra.bold
    if "indent" in keys:
        row["indent"] = extra.indent
    else:
        row["x0"] = round(block.x0)
    row["x1"] = round(block.x1, X1_DIGITS)
    row["fs"] = block.font_size
    row["text"] = block.text
    return json.dumps(row, ensure_ascii=False)


def instructions_for(keys: frozenset[str]) -> str:
    """Keeps a marked line only when its key is on, and names the indent where it replaces x0."""
    lines: list[str] = []
    for line in PARAGRAPH_INSTRUCTIONS_PATH.read_text(encoding="utf-8").splitlines():
        marker = re.match(r"^\{(\w+)\} ", line)
        if marker is None:
            lines.append(line)
        elif marker.group(1) in keys:
            lines.append(line[marker.end() :])
    text = "\n".join(lines).strip()
    if "indent" in keys:
        text = text.replace("the left edge x0", "the indent")
    return f"{text}\n\n{PARAGRAPH_FORMAT_PATH.read_text(encoding='utf-8').strip()}"


def render_prompt(path: list[str], rows: list[str]) -> str:
    return "SECTION\n" + "\n".join(path or [NO_PATH_LABEL]) + "\n\nBLOCKS\n" + "\n".join(rows)


def window_errors(response: GroupedBlocks, shown_ids: list[int]) -> list[str]:
    flat = [block_id for ids in response.paragraphs for block_id in ids]
    counts = Counter([*flat, *response.skipped])
    missing = sorted(set(shown_ids) - counts.keys())
    unknown = sorted(counts.keys() - set(shown_ids))
    repeated = sorted(block_id for block_id, count in counts.items() if count > 1)
    errors: list[str] = []
    if any(not ids for ids in response.paragraphs):
        errors.append("empty paragraph")
    if missing:
        errors.append(f"ids missing: {missing}")
    if unknown:
        errors.append(f"ids not shown: {unknown}")
    if repeated:
        errors.append(f"ids repeated: {repeated}")
    if flat != sorted(set(flat)):
        errors.append("ids in paragraphs are not ascending")
    return errors


def parse_answer(prefix: str, completion: str) -> GroupedBlocks:
    """Reads the last JSON object the model wrote.

    A restart or a self-correction after the prefilled answer supersedes it, and prose or fences
    after the object are dropped.
    """
    restarts = [m.start() for m in ANSWER_START.finditer(completion)]
    text = completion[restarts[-1] :] if restarts else prefix + completion
    data, _ = json.JSONDecoder().raw_decode(text)
    return GroupedBlocks.model_validate(data)


class Answer(BaseModel):
    completion: str
    response: GroupedBlocks | None
    error: str


class Grouper:
    def __init__(
        self,
        chat: BaseChatModel,
        window: int,
        keys: frozenset[str],
        extras: dict[int, RowExtras],
    ) -> None:
        self.chat = chat
        self.system = SystemMessage(content=instructions_for(keys))
        self.window = window
        self.keys = keys
        self.extras = extras

    def ask_prefill(self, prompt: str, prefix: str) -> Answer:
        result = self.chat.invoke(
            [self.system, HumanMessage(content=prompt), AIMessage(content=prefix)],
            extra_body=CONTINUE_FINAL_MESSAGE,
            config={"run_name": RUN_NAME},
        )
        completion = result.content if isinstance(result.content, str) else ""
        try:
            response = parse_answer(prefix, completion)
        except ValueError as error:
            return Answer(completion=completion, response=None, error=str(error))
        return Answer(completion=completion, response=response, error="")

    def process_window(self, window: Window) -> WindowOutcome:
        carried = window.carried
        lead = carried.blocks if carried else []
        shown = [*lead, *window.chunk]
        shown_ids = [block.id for block in shown]
        lead_ids = [block.id for block in lead]
        rows = [render_row(block, self.extras[block.id], self.keys) for block in shown]
        prompt = render_prompt(window.path, rows)
        prefix = PREFIX_START + ", ".join(str(block_id) for block_id in lead_ids)
        started = time.perf_counter()
        answer = self.ask_prefill(prompt, prefix)
        response = answer.response
        errors = (
            [f"{UNPARSEABLE}: {answer.error}"]
            if response is None
            else window_errors(response, shown_ids)
        )
        record = WindowRecord(
            path=window.path,
            shown_ids=shown_ids,
            prompt=prompt,
            prefix=prefix,
            completion=answer.completion,
            response=None if response is None else response.model_dump(),
            errors=errors,
            seconds=time.perf_counter() - started,
        )
        if response is None or errors:
            logger.warning("window %s..%s rejected: %s", shown_ids[0], shown_ids[-1], errors)
            alone = [new_group(block) for block in window.chunk]
            return WindowOutcome(
                groups=[*([carried] if carried else []), *alone], skipped=[], record=record
            )
        # The carried paragraph is rebuilt from the answer: a restart may regroup its blocks.
        by_id = {block.id: block for block in shown}
        groups: list[Group] = []
        for ids in response.paragraphs:
            group = new_group(by_id[ids[0]])
            for block_id in ids[1:]:
                add_block(group, by_id[block_id])
            groups.append(group)
        skipped = [by_id[block_id] for block_id in response.skipped if block_id not in lead_ids]
        return WindowOutcome(groups=groups, skipped=skipped, record=record)

    def group_section(self, section: Section) -> SectionResult:
        if len(section.blocks) == 1:
            return SectionResult(
                path=section.path, groups=[new_group(section.blocks[0])], skipped=[], windows=[]
            )
        groups: list[Group] = []
        skipped: list[Block] = []
        windows: list[WindowRecord] = []
        carried: Group | None = None
        for start in range(0, len(section.blocks), self.window):
            chunk = section.blocks[start : start + self.window]
            outcome = self.process_window(Window(path=section.path, carried=carried, chunk=chunk))
            groups.extend(outcome.groups[:-1])
            carried = outcome.groups[-1] if outcome.groups else None
            skipped.extend(outcome.skipped)
            windows.append(outcome.record)
        if carried is not None:
            groups.append(carried)
        return SectionResult(path=section.path, groups=groups, skipped=skipped, windows=windows)


def block_row(block: Block, extras: dict[int, RowExtras], keys: frozenset[str]) -> str:
    return render_row(block, extras[block.id], keys)


def boundaries(paragraphs: list[list[int]]) -> set[tuple[int, int]]:
    paragraph_of: dict[int, int] = {}
    for number, ids in enumerate(paragraphs):
        for block_id in ids:
            paragraph_of[block_id] = number
    ordered = sorted(paragraph_of)
    return {
        (before, after)
        for before, after in pairwise(ordered)
        if paragraph_of[before] != paragraph_of[after]
    }


def precision_recall_f1(predicted: set, gold: set, label: str) -> dict[str, float]:
    hits = len(predicted & gold)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return {f"{label}_precision": precision, f"{label}_recall": recall, f"{label}_f1": f1}


def gold_metrics(results: list[SectionResult], gold_path: Path) -> dict[str, float]:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    predicted_paragraphs = [group.ids for result in results for group in result.groups]
    predicted_skipped = {block.id for result in results for block in result.skipped}
    metrics = precision_recall_f1(
        boundaries(predicted_paragraphs), boundaries(gold["paragraphs"]), "boundary"
    )
    metrics.update(precision_recall_f1(predicted_skipped, set(gold["skipped"]), "skipped"))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--odl", type=Path, required=True)
    parser.add_argument("--headings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--keys", choices=list(KEY_SETS), default="baseline")
    args = parser.parse_args()

    blocks = flatten_blocks(json.loads(args.odl.read_text(encoding="utf-8")))
    sectioned = assign_sections(blocks, parse_headings(args.headings))
    sections = section_runs(sectioned)
    keys = KEY_SETS[args.keys]
    extras = derive_extras(blocks)
    grouper = Grouper(build_chat_model(get_settings()), args.window, keys, extras)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(grouper.group_section, sections))
    seconds_total = time.perf_counter() - started

    args.out.mkdir(parents=True, exist_ok=True)
    groups = [(result.path, group) for result in results for group in result.groups]
    paragraph_lines: list[str] = []
    for seq, (path, group) in enumerate(groups):
        pages = ",".join(str(page) for page in group.pages)
        paragraph_lines.append(
            f"#{seq}\tpages={pages}\tpath={' > '.join(path)}\tids={group.ids[0]}-{group.ids[-1]}"
        )
        paragraph_lines.extend([group.text, ""])
    skipped = [block for result in results for block in result.skipped]
    records = [record for result in results for record in result.windows]
    (args.out / f"{args.name}.paragraphs.txt").write_text(
        "\n".join(paragraph_lines) + "\n", encoding="utf-8"
    )
    (args.out / f"{args.name}.skipped.txt").write_text(
        "".join(block_row(block, extras, keys) + "\n" for block in skipped), encoding="utf-8"
    )
    (args.out / f"{args.name}.windows.jsonl").write_text(
        "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
    )

    texts = [group.text for _, group in groups]
    metrics: dict[str, float | int] = {
        "blocks": len(sectioned),
        "sections": len(sections),
        "sections_called": sum(1 for result in results if result.windows),
        "windows": len(records),
        "rejected_windows": sum(1 for record in records if record.errors),
        "paragraphs": len(groups),
        "skipped": len(skipped),
        "lowercase_start_paragraphs": sum(1 for text in texts if text[0].islower()),
        "lone_bullet_paragraphs": sum(
            1 for text in texts if BULLET_START.match(text) and "\n" not in text
        ),
        "max_paragraph_blocks": max(len(group.ids) for _, group in groups),
        "paragraphs_over_20_blocks": sum(
            1 for _, group in groups if len(group.ids) > OVER_MERGE_BLOCKS
        ),
        "merges_total": len(sectioned) - len(groups) - len(skipped),
        "seconds_total": round(seconds_total, SECONDS_DIGITS),
        "seconds_per_window_mean": round(
            sum(record.seconds for record in records) / len(records) if records else 0.0,
            SECONDS_DIGITS,
        ),
    }
    if args.gold is not None:
        metrics.update(gold_metrics(results, args.gold))
    line = json.dumps(metrics)
    (args.out / f"{args.name}.metrics.json").write_text(line + "\n", encoding="utf-8")
    print(line)


if __name__ == "__main__":
    main()

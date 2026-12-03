"""Splits the gold CQs of sen and equi into three groups (no model call).

    uv run -q --python 3.12 --with pypdf python external/5_queryability/gold_groups.py

- no_answer:       the expected answer does not occur in the source document
- in_doc_fewshot:  it occurs, and the CQ is one of the 11 example CQs of the gold's own generation prompt
                   (gold.is_fewshot: word for word, case and end punctuation aside)
- in_doc_other:    it occurs, and the CQ is not an example copy

"Occurs" is gold.answer_in on the text of the whole PDF (pypdf): normalized (textnorm.norm), leading
article dropped, whole words. Thousands separators are dropped first on both sides, so 500,000 and
500000 match. A string check: a paraphrased answer counts as absent, a common word as present.

Output: gold_groups.json (counts) and gold_groups.jsonl (one row per gold CQ) next to this script.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lib"))
from gold import GOLD, answer_in, is_fewshot, load_gold  # noqa: E402
from textnorm import norm  # noqa: E402

INPUTS = HERE.parents[1] / "pdfs"
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def doc_text(document: str) -> str:
    text = " ".join(p.extract_text() or "" for p in PdfReader(INPUTS / f"{document}.pdf").pages)
    return " " + norm(THOUSANDS.sub("", text)) + " "


def group(cq: dict, text: str) -> str:
    if not answer_in(text, THOUSANDS.sub("", cq["answer"] or "")):
        return "no_answer"
    return "in_doc_fewshot" if is_fewshot(cq["question"]) else "in_doc_other"


def main() -> None:
    rows, counts = [], {}
    for document in ("sen", "equi"):
        text = doc_text(document)
        c = Counter()
        for cq in load_gold(document):
            g = group(cq, text)
            c[g] += 1
            c["fewshot_" + ("yes" if is_fewshot(cq["question"]) else "no")] += 1
            rows.append({"key": cq["key"], "document": document, "group": g, "fewshot": is_fewshot(cq["question"]),
                         "question": cq["question"], "answer": cq["answer"]})
        counts[document] = {"cqs": sum(c[g] for g in ("no_answer", "in_doc_fewshot", "in_doc_other")), **dict(c)}
    out = {"note": "gold CQs by whether the expected answer string occurs in the source PDF and whether the CQ "
                   "copies an example of the gold prompt; see gold_groups.py", "counts": counts}
    (HERE / "gold_groups.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "gold_groups.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    # self-check of the number rule: 500,000 in a text matches the answer 500000
    assert answer_in(" " + norm(THOUSANDS.sub("", "a face amount of $500,000 is")) + " ", THOUSANDS.sub("", "500000"))
    main()

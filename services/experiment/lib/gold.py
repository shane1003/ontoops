"""The life-insurance gold CQs (sen, equi) and the targets they are asked of, shared by the experiments.
load_gold keys each CQ as page-index-position; answer_in is the rough string check of the expected answer
in a TTL text (normalized, leading article dropped, whole words)."""

import csv
import json
from pathlib import Path

from textnorm import norm

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "external" / "data" / "cq_generator.jsonl"  # copy of ontoops-experiment-v1-5 data/life-insurance-synthetic/v1/gold
TARGETS = {
    "sen": ["ontoops-sen-r0", "ontoops-sen-r1", "ontoops-sen-r2", "base_sen", "multi_sen"],
    "equi": ["ontoops-equi-r0", "ontoops-equi-r1", "ontoops-equi-r2", "copy", "multi_qa_2"],
}

def load_gold(document: str) -> list[dict]:
    # same keys as e3_eval.load_gold
    rs = [json.loads(x) for x in GOLD.read_text(encoding="utf-8").splitlines() if x.strip()]
    rs = [r for r in rs if r["document"] == f"{document}.pdf"]
    for i, r in enumerate(rs):
        r["key"] = f"{r['page']}-{r['index']}-{i}"
    return rs


def ans(text: str) -> str:
    a = norm(text or "")
    return a[4:] if a.startswith("the ") else a[2:] if a.startswith("a ") else a


def contains(hay: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {hay} "


def ttl_text(name: str) -> str:
    if name.startswith("ontoops-"):
        _, doc, r = name.split("-")
        with open(ROOT / "runs" / "index.tsv", encoding="utf-8") as f:
            row = next(x for x in csv.DictReader(f, delimiter="\t") if x["slug"] == doc and f"r{x['run']}" == r)
        files = sorted((ROOT / "runs" / row["document_id"]).glob("*.tbox.ttl")) + sorted((ROOT / "runs" / row["document_id"]).glob("*.abox.ttl"))
    else:
        files = [ROOT / "baselines" / "towards_automated_ontology_generation" / "ontology" / f"{name}.ttl"]
    return " " + norm(" ".join(f.read_text(encoding="utf-8") for f in files)) + " "


def answer_in(text: str, answer: str) -> bool:
    a = norm(answer)
    a = a[4:] if a.startswith("the ") else a[2:] if a.startswith("a ") else a
    return bool(a) and f" {a} " in text


# The 11 example CQs in the prompt that generated the gold CQs (towards_automated_ontology_generation
# agents/cq_generator.py, commit aa2fb01). The gold copies each of them verbatim on several pages.
FEWSHOT_CQS = [
    "What is the name of the event when a policy's coverage is terminated at the owner's request?",
    "Who is the agent participant in a 'Cancellation' event?",
    "What is the object participant in a 'Cancellation' event?",
    "What is the required manner for initiating a 'Cancellation' event?",
    "What is the numeric value of the death benefit?",
    "What is the currency unit of the death benefit?",
    "What is the duration of the reinstatement period?",
    "What event marks the beginning of the reinstatement period interval?",
    "What event causes a transition from the 'Active' state to the 'In Grace Period' state?",
    "What is the maximum duration a policy can be in the 'In Grace Period' state?",
    "What state does the policy enter if a premium is not paid by the end of the Grace Period?",
]


def _q(text: str) -> str:
    return text.lower().strip(" ?.\"")


_FEWSHOT = {_q(q) for q in FEWSHOT_CQS}


def is_fewshot(question: str) -> bool:
    """True when a gold CQ is one of the prompt's example CQs, word for word (case and end punctuation aside)."""
    return _q(question) in _FEWSHOT

"""Where each gold CQ of sen and equi comes from: Claude reads the whole source document and labels the
question and the answer of every gold CQ separately.

    U="uv run -q --python 3.12 --with anthropic --with openai --with rdflib --with pypdf"
    $U python external/5_queryability/gold_origin.py pilot --n 5   # a few CQs, printed, nothing written
    $U python external/5_queryability/gold_origin.py run           # all 310 CQs -> runs/.../gold_origin/raw.jsonl
    $U python external/5_queryability/gold_origin.py score         # gold_origin.jsonl/.json/_review.tsv here

Labels (question and answer each):
  1a  in the document in (nearly) the same words
  1b  in the document, said in other words
  2a  the concept or fact is in the document, the CQ's term is not (the gold named, labelled or unitized it)
  2b  the concept or fact is not in the document
  na  answer only: the gold answer is N/A or says there is no answer
CQ origin: "doc" when question and answer are both 1a/1b (or na); else "no_concept" when either is 2b,
else "no_term". coined_name marks a name or label the document never uses as one. Template words of the gold prompt (event, agent/object participant, state, transition,
interval, currency unit, numeric value) are not domain terms and are not judged; a name in quotes is.

fewshot_basis (string rules, no model): copy_qa = question and answer are an example of the gold prompt word
for word; copy_q = the question is, the answer is not; template = the question opens like one of the 11
examples with the slot filled; variant = it uses a quoted event/state name or a participant role; free = none.
a_evidence_on_page: the answer evidence is on the CQ's page or a neighbouring one (the generator saw one page).

Every evidence quote is checked against the document text (normalized, whitespace collapsed); a quote that
is not found is flagged in the review file. Model and key as judges/claude_judge.py, direct calls, the
document as a cached system block.
"""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "judges")]
from gold import FEWSHOT_CQS, GOLD, _q, ans, load_gold  # noqa: E402
from textnorm import norm  # noqa: E402
import claude_judge as cj  # noqa: E402

INPUTS = ROOT / "pdfs"
OUT = ROOT / "runs" / "external" / "5_queryability" / "gold_origin"
LABELS = ["1a", "1b", "2a", "2b"]
PART = {"type": "object", "properties": {"label": {"type": "string"}, "terms_not_in_doc": {"type": "array", "items": {"type": "string"}},
                                         "coined_name": {"type": "boolean"}, "evidence": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["label", "terms_not_in_doc", "coined_name", "evidence", "reason"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {"question": {**PART, "properties": {**PART["properties"], "label": {"type": "string", "enum": LABELS}}},
                                           "answer": {**PART, "properties": {**PART["properties"], "label": {"type": "string", "enum": LABELS + ["na"]}}}},
          "required": ["question", "answer"], "additionalProperties": False}

SYSTEM = """You check whether a competency question (CQ) and its expected answer come from the document below.
Judge the QUESTION and the ANSWER separately, each with one label:
  1a  the document states it in (nearly) the same words
  1b  the document states the same content in other words (paraphrase, other inflection, a summary of one passage)
  2a  the document describes the concept or fact, but a term the CQ uses does not occur in the document in any
      word form (e.g. "USD" where the document only writes "$")
A word occurs when the same word occurs in any inflection or derivation (cancel/cancellation, revoke/revocation,
accrue/accrual): that is 1b, not 2a. Search the document for each word before calling it absent.
A symbol spelled out as its word (% -> percent) is 1b; a code or a synonym the document does not use (USD for $,
policyholder for Policyowner) is 2a. If terms_not_in_doc is not empty, the label is 2a or 2b.
  2b  the document does not contain the concept or fact at all
  na  ANSWER only: the expected answer is "N/A" or says there is no answer
For the question, judge only its domain content. Template words of the CQ generator are not domain terms and
their absence does not count: event, agent participant, object participant, state, transition, interval,
currency unit, numeric value, "the name of the event". A name in quotes ('Active', 'Cancellation') or any
other domain word is judged.
terms_not_in_doc: the CQ's domain words or names (question part) or answer words that do not occur in the
document in any word form, template words excluded; empty when all occur. coined_name: true when the CQ uses a
name or label (an event name, state name, class name, unit) that the document never uses as a name, even if its
words occur (e.g. "Interest Accrual" for "interest will accrue"; the 'Active' state). evidence: the shortest passage copied word for word from the document that
supports the label (empty for 2b). reason: one sentence.

<document>
{doc}
</document>"""


def doc_text(document: str) -> str:
    return "\n".join(f"[page {i + 1}]\n{p.extract_text() or ''}" for i, p in enumerate(PdfReader(INPUTS / f"{document}.pdf").pages))


def items() -> list[dict]:
    return [{**cq, "document": d} for d in ("sen", "equi") for cq in load_gold(d)]


def ask(c, docs: dict, cq: dict) -> dict:
    msg = c.messages.create(
        model=cj.MODEL, max_tokens=1024, thinking=cj.THINKING,
        system=[{"type": "text", "text": SYSTEM.replace("{doc}", docs[cq["document"]]), "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": f"Page of the CQ: {cq['page']}\nQuestion: {cq['question']}\nExpected answer: {cq['answer']}"}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    text = next(b.text for b in msg.content if b.type == "text")
    return {"key": cq["key"], "document": cq["document"], "out": json.loads(text), "usage": msg.usage.model_dump()}


def run(todo: list[dict]) -> list[dict]:
    c, docs = cj.client(), {d: doc_text(d) for d in ("sen", "equi")}
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda cq: ask(c, docs, cq), todo))


# expected answers of the 11 example CQs in the gold prompt (agents/cq_generator.py, aa2fb01), in FEWSHOT_CQS order
FEWSHOT_ANSWERS = ["Cancellation", "the Policy Owner", "the Policy", "written notice", "500000", "USD", "5 years",
                   "the date of lapse", "a missed premium payment", "31 days", "Lapsed"]
# question openings of the 11 examples, the slot left open
TEMPLATES = [r"^what is the name of the event when ", r"^who is the agent participant in an? ", r"^what is the object participant in an? ",
             r"^what is the required manner for initiating an? ", r"^what is the numeric value of ", r"^what is the currency unit of ",
             r"^what is the duration of ", r"^what event marks the beginning of ", r"^what event causes a transition from ",
             r"^what is the maximum duration a policy can (be|remain) in ", r"^what state does the policy enter "]
COPY_ANSWER = {_q(q): ans(x) for q, x in zip(FEWSHOT_CQS, FEWSHOT_ANSWERS)}


def fewshot_basis(question: str, answer: str) -> str:
    """copy_qa / copy_q / template / variant / free: how closely a gold CQ follows the prompt's examples (string rules)."""
    q = _q(question)
    if q in COPY_ANSWER:
        return "copy_qa" if ans(answer) == COPY_ANSWER[q] else "copy_q"
    if any(re.search(t, q) for t in TEMPLATES):
        return "template"
    return "variant" if re.search(r"'[^']+' (event|state)| participants? ", q) else "free"


def origin(q: str, a: str) -> str:
    if "2b" in (q, a):
        return "no_concept"
    return "no_term" if "2a" in (q, a) else "doc"


def found(quote: str, flat: str) -> bool:
    return not quote or " ".join(norm(quote).split()) in flat


def on_page(quote: str, pages: list[str], page: int) -> bool | None:
    """Answer evidence on the CQ's page or a neighbour (a clause can run over a page break); the gold generator
    saw one page at a time. None when there is no evidence."""
    q = " ".join(norm(quote).split())
    return any(q in pages[i] for i in (page - 2, page - 1, page) if 0 <= i < len(pages)) if q else None


def score() -> None:
    raw = {(r["document"], r["key"]): r for r in map(json.loads, (OUT / "raw.jsonl").read_text(encoding="utf-8").splitlines())}
    flat = {d: " ".join(norm(doc_text(d)).split()) for d in ("sen", "equi")}
    pages = {d: [" ".join(norm(x.extract_text() or "").split()) for x in PdfReader(INPUTS / f"{d}.pdf").pages] for d in ("sen", "equi")}
    groups = {(r["document"], r["key"]): r["group"] for r in map(json.loads, (HERE / "gold_groups.jsonl").read_text(encoding="utf-8").splitlines())}
    rows, counts = [], {}
    for cq in items():
        o = raw[(cq["document"], cq["key"])]["out"]
        q, a = o["question"], o["answer"]
        row = {"document": cq["document"], "key": cq["key"], "page": cq["page"], "question": cq["question"], "answer": cq["answer"],
               "origin": origin(q["label"], a["label"]), "q_label": q["label"], "a_label": a["label"],
               "q_terms_not_in_doc": q["terms_not_in_doc"], "a_terms_not_in_doc": a["terms_not_in_doc"],
               "q_evidence": q["evidence"], "a_evidence": a["evidence"], "q_reason": q["reason"], "a_reason": a["reason"],
               "q_coined_name": q["coined_name"], "a_coined_name": a["coined_name"],
               "terms_found_anyway": [t for t in q["terms_not_in_doc"] + a["terms_not_in_doc"] if norm(t) and f" {norm(t)} " in f" {flat[cq['document']]} "],
               "a_evidence_on_page": on_page(a["evidence"], pages[cq["document"]], int(cq["page"])),
               "evidence_found": found(q["evidence"], flat[cq["document"]]) and found(a["evidence"], flat[cq["document"]]),
               "string_group": groups[(cq["document"], cq["key"])], "fewshot_basis": fewshot_basis(cq["question"], cq["answer"])}
        rows.append(row)
        c = counts.setdefault(cq["document"], Counter())
        c["cqs"] += 1
        for k in ("origin", "q_label", "a_label"):
            c[f"{k}:{row[k]}"] += 1
        c[f"string_group:{row['string_group']}->origin:{row['origin']}"] += 1
        c[f"fewshot_basis:{row['fewshot_basis']}"] += 1
        c[f"fewshot_basis:{row['fewshot_basis']}->origin:{row['origin']}"] += 1
        if row["origin"] == "doc" and row["a_evidence_on_page"] is not None:
            c[f"fewshot_basis:{row['fewshot_basis']}->doc_evidence_on_page:{row['a_evidence_on_page']}"] += 1
        c["evidence_not_found"] += not row["evidence_found"]
        c["coined_name"] += q["coined_name"] or a["coined_name"]
        c["terms_found_anyway"] += bool(row["terms_found_anyway"])
    same = {}
    for r in rows:
        same.setdefault((r["document"], r["question"].lower(), r["answer"]), set()).add(r["origin"])
    for r in rows:
        r["same_cq_disagrees"] = len(same[(r["document"], r["question"].lower(), r["answer"])]) > 1
        counts[r["document"]]["same_cq_disagrees"] += r["same_cq_disagrees"]
    usage = Counter()
    for r in raw.values():
        usage.update({k: v for k, v in r["usage"].items() if isinstance(v, int)})
    res = {"model": cj.MODEL, "note": "gold CQ origin by Claude reading the whole document; see gold_origin.py",
           "counts": {d: dict(sorted(c.items())) for d, c in counts.items()}, "usage": dict(usage)}
    (HERE / "gold_origin.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "gold_origin.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    cols = ["document", "key", "page", "origin", "q_label", "a_label", "question", "answer", "q_terms_not_in_doc",
            "a_terms_not_in_doc", "q_coined_name", "a_coined_name", "terms_found_anyway", "q_evidence", "a_evidence", "q_reason", "a_reason", "evidence_found", "same_cq_disagrees", "string_group", "fewshot_basis", "a_evidence_on_page"]
    review = [r for r in rows if r["origin"] != "doc" or not r["evidence_found"] or r["terms_found_anyway"] or r["same_cq_disagrees"] or r["string_group"] == "no_answer"]
    with open(HERE / "gold_origin_review.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(["no", *cols, "decision", "memo"]) + "\n")
        for i, r in enumerate(review, 1):
            f.write("\t".join([str(i), *(" | ".join(v) if isinstance(v := r[k], list) else str(v).replace("\t", " ").replace("\n", " ") for k in cols), "", ""]) + "\n")
    print(json.dumps(res["counts"], ensure_ascii=False, indent=1), f"\nreview rows: {len(review)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "run", "score"])
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--keys", nargs="*", help="pilot only: document:key, e.g. sen:2-5-16")
    a = p.parse_args()
    if a.cmd == "pilot":
        todo = [x for x in items() if f"{x['document']}:{x['key']}" in a.keys] if a.keys else items()[: a.n]
        for r in run(todo):
            print(json.dumps(r, ensure_ascii=False))
    elif a.cmd == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        rs = run(items())
        (OUT / "raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        print(len(rs), "->", OUT / "raw.jsonl")
    else:
        score()


if __name__ == "__main__":
    main()

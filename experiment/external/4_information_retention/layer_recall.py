"""Answer recall by pipeline layer: is the expected answer of a reference CQ still present in the final
output of each stage? Calls no model; every value is a lower bound (a different wording counts as a miss).

    python3 layer_recall.py      # writes sen_equi_layer_recall.json, ipb_layer_recall.json, *_per_item.tsv

Reference items:
- sen, equi: the answer of each gold CQ (149, 161), as in E3.
- IPB: the answer items of the external SELECT CQs (306), split as in E8 (ipb.items).

Layers (one element = one string; an item is present when its normalized form occurs as whole words in a
single element, so a match never spans two elements):
- paragraph: the text of each paragraph (paragraph.jsonl); the upper bound, what the document says.
- cq: question and answer of each final CQ (cq_product).
- triple: "subject predicate object annotation" of each final triple (triple_product).
- class: each surface form (pref, alter, hidden) of each entity of kind class (onto_entity).
- predicate: each surface form of each property (onto_property).
- abox: each surface form of each entity of kind individual, and each object_text of an asserts edge whose
  subject is an individual (onto_edge); what abox.ttl writes as labels and literal values.
- ontology: class, predicate, abox, and the object_text of every other edge; what tbox.ttl + abox.ttl carry.
Loss between triple and ontology (items in a final triple but in no ontology element), first matching
reason: annotation_only (the item is only in the annotation of its triples; annotations are not carried
past triple_product), not_supported (no triple holding it is supported by a CQ, so none reaches
concept_triple), reworded (it reaches concept_triple but the concept triple no longer contains it), and
not_edge (it is in a concept triple that did not become an edge, e.g. a value subject).
annotated_triples: final triples with a non-empty annotation.
Normalization: E2 norm (NFKC, lower case, punctuation removed), leading article dropped (as in gold.answer_in).
"""

import csv
import json
import statistics
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
from gold import ans, load_gold  # noqa: E402
from ipb import items, rows  # noqa: E402
from textnorm import norm  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAYERS = ["paragraph", "cq", "triple", "class", "predicate", "abox", "ontology"]


def elements(doc_dir: Path) -> dict[str, list[str]]:
    r = lambda t: rows(doc_dir, t)
    forms = lambda x: [x["pref"], *x.get("alter", []), *x.get("hidden", [])]
    ents = r("onto_entity")
    kind = {e["entity_id"]: e["kind"] for e in ents}
    edges = r("onto_edge")
    out = {
        "paragraph": [p["text"] for p in r("paragraph")],
        "cq": [f"{c['question']} {c.get('answer', '')}" for c in r("cq_product")],
        "triple": [" ".join(str(t.get(k) or "") for k in ("subject", "predicate", "object", "annotation")) for t in r("triple_product")],
        "class": [f for e in ents if e["kind"] == "class" for f in forms(e)],
        "predicate": [f for p in r("onto_property") for f in forms(p)],
        "abox": [f for e in ents if e["kind"] == "individual" for f in forms(e)]
                + [e["object_text"] for e in edges if e.get("object_text") and kind.get(e["subject_entity_id"]) == "individual"],
    }
    out["ontology"] = out["class"] + out["predicate"] + out["abox"] + [e["object_text"] for e in edges if e.get("object_text")]
    return {k: [f" {norm(x)} " for x in v if x] for k, v in out.items()}


def loss_reasons(doc_dir: Path, lost: list[str]) -> dict:
    has = lambda a, x: f" {a} " in f" {norm(x)} "
    tp = rows(doc_dir, "triple_product")
    ct = {c["concept_triple_id"]: c for c in rows(doc_dir, "concept_triple")}
    src = {}
    for x in rows(doc_dir, "concept_triple_source"):
        src.setdefault(x["triple_id"], []).append(x["concept_triple_id"])
    spo = lambda t: f"{t['subject']} {t['predicate']} {t['object']}"
    out = {"annotation_only": 0, "not_supported": 0, "reworded": 0, "not_edge": 0}
    for item in lost:
        a = ans(item)
        hit = [t for t in tp if has(a, spo(t) + " " + str(t.get("annotation") or ""))]
        if all(not has(a, spo(t)) for t in hit):
            out["annotation_only"] += 1
        elif not any(t["triple_id"] in src for t in hit if has(a, spo(t))):
            out["not_supported"] += 1
        elif not any(has(a, spo(ct[c])) for t in hit for c in src.get(t["triple_id"], [])):
            out["reworded"] += 1
        else:
            out["not_edge"] += 1
    return out


def present(item: str, els: list[str]) -> bool:
    a = ans(item)
    return bool(a) and any(f" {a} " in e for e in els)


def index(slugs):
    with open(ROOT / "runs" / "index.tsv", encoding="utf-8") as f:
        return [x for x in csv.DictReader(f, delimiter="\t") if x["slug"] in slugs and x["status"] == "done"]


def reference(slug: str) -> list[dict]:
    if slug in ("sen", "equi"):
        return [{"key": g["key"], "item": g["answer"], "question": g["question"]} for g in load_gold(slug)]
    with open(ROOT / "external" / "data" / "ipb_cq_external.tsv", encoding="utf-8") as f:
        cqs = [c for c in csv.DictReader(f, delimiter="\t") if c["type"] == "SELECT"]
    return [{"key": f"{c['id']}#{i}", "item": it, "question": c["cq"]} for c in cqs for i, it in enumerate(items(c["answer"]))]


def run(slugs: tuple, out_name: str) -> None:
    result, per = {"note": "deterministic, lower bound; item present in one element of the layer", "layers": LAYERS, "runs": {}}, []
    for row in index(slugs):
        els = elements(ROOT / "runs" / row["document_id"])
        refs = reference(row["slug"])
        name = f"{row['slug']}-r{row['run']}"
        hits = []
        for x in refs:
            h = {k: present(x["item"], els[k]) for k in LAYERS}
            hits.append(h)
            per.append({"run": name, "key": x["key"], **h, "item": x["item"], "question": x["question"]})
        n = len(refs)
        tp = rows(ROOT / "runs" / row["document_id"], "triple_product")
        lost = [x["item"] for x, h in zip(refs, hits) if h["triple"] and not h["ontology"]]
        in_para = [h for h in hits if h["paragraph"]]
        result["runs"][name] = {
            "items": n,
            "elements": {k: len(v) for k, v in els.items()},
            "present": {k: sum(h[k] for h in hits) for k in LAYERS},
            "rate": {k: sum(h[k] for h in hits) / n for k in LAYERS},
            # of the items the text states: kept by which final layer
            "of_paragraph": {k: sum(h[k] for h in in_para) / len(in_para) for k in LAYERS[1:]} if in_para else {},
            "only_in_paragraph": sum(h["paragraph"] and not any(h[k] for k in LAYERS[1:]) for h in hits),
            "in_triple_not_ontology": sum(h["triple"] and not h["ontology"] for h in hits),
            "in_ontology_not_triple": sum(h["ontology"] and not h["triple"] for h in hits),
            "loss_triple_to_ontology": loss_reasons(ROOT / "runs" / row["document_id"], lost),
            "triples": len(tp),
            "annotated_triples": sum(bool((t.get("annotation") or "").strip()) for t in tp),
        }
    names = list(result["runs"])
    for slug in slugs:
        rs = [result["runs"][k] for k in names if k.startswith(slug + "-")]
        if rs:
            result[f"{slug}-mean"] = {k: statistics.mean(r["rate"][k] for r in rs) for k in LAYERS}
    (HERE / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(HERE / out_name.replace(".json", "_per_item.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        cols = ["run", "key", *LAYERS, "item", "question"]
        w.writerow(cols)
        for x in per:
            w.writerow([x[c] for c in cols])
    for k, v in result["runs"].items():
        print(k, v["items"], " ".join(f"{l}={v['present'][l]}" for l in LAYERS),
              f"only_para={v['only_in_paragraph']} triple_not_onto={v['in_triple_not_ontology']} {v['loss_triple_to_ontology']} "
              f"annotated={v['annotated_triples']}/{v['triples']}")


def main() -> None:
    run(("sen", "equi"), "sen_equi_layer_recall.json")
    run(("IPB",), "ipb_layer_recall.json")


if __name__ == "__main__":
    main()

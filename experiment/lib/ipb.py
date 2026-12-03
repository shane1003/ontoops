"""IPB run access shared by the experiments: rows of a dump table, answer items of an external CQ,
word sets and Jaccard, and Run (paragraph numbers, triples reaching the TBox, our CQs, entity forms, edges)."""

import json
import re
from collections import defaultdict
from pathlib import Path

from textnorm import fold, loose_keys, norm

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
NUMBER = re.compile(r"\s*([1-9A-D]-\d+)\.\s")
REF = re.compile(r"\b([1-9A-D]-\d+)\b")


def rows(doc_dir: Path, table: str) -> list[dict]:
    path = doc_dir / f"{table}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def items(answer: str) -> list[str]:
    out = []
    for part in answer.split(";"):
        part = re.sub(r"\([^)]*\)", "", part).replace("&", " and ").strip()
        if not part or part.startswith("…") or part.startswith("..."):
            continue
        out.append(part)
    return out


def words(text: str) -> set[str]:
    return {fold(w) for w in norm(text).split()}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


class Run:
    def __init__(self, slug: str, r: str, doc_id: str) -> None:
        d = RUNS / doc_id
        self.name = f"{slug}-r{r}"
        paragraphs = rows(d, "paragraph")
        self.by_number = {}
        for p in paragraphs:
            m = NUMBER.match(p["text"])
            if m:
                self.by_number.setdefault(m.group(1), p["paragraph_id"])
        triples = rows(d, "triple_product")
        self.triple_para = {t["triple_id"]: t["paragraph_id"] for t in triples}
        self.para_with_triples = set(self.triple_para.values())
        reached = set()
        for table in ("onto_entity_source", "onto_property_source", "onto_edge_source"):
            for s in rows(d, table):
                if s["triple_id"] in self.triple_para:
                    reached.add(self.triple_para[s["triple_id"]])
        self.para_in_tbox = reached
        self.cqs = [(c["paragraph_id"], c["question"]) for c in rows(d, "cq_product")]
        self.cq_norm = {norm(q) for _, q in self.cqs}
        self.cq_words = [(pid, words(q)) for pid, q in self.cqs]

        # nodes: entity ids and literal object texts; each with its surface forms
        self.forms = defaultdict(set)  # node -> normalized forms
        self.loose = defaultdict(set)  # node -> loose keys
        for e in rows(d, "onto_entity"):
            for label in [e["pref"], *e.get("alter", []), *e.get("hidden", [])]:
                self.forms[e["entity_id"]].add(norm(label))
                self.loose[e["entity_id"]] |= loose_keys(label)
        self.edges = []
        for e in rows(d, "onto_edge"):
            obj = e["object_entity_id"]
            if obj is None and e.get("object_text"):
                obj = "lit:" + e["edge_id"]
                self.forms[obj].add(norm(e["object_text"]))
                self.loose[obj] |= loose_keys(e["object_text"])
            if obj:
                self.edges.append((e["subject_entity_id"], obj))
        self.neighbors = defaultdict(set)
        for s, o in self.edges:
            self.neighbors[s].add(o)
            self.neighbors[o].add(s)
        self.form_index = defaultdict(set)
        for node, fs in self.forms.items():
            for f in fs:
                self.form_index[f].add(node)
        self.loose_index = defaultdict(set)
        for node, ks in self.loose.items():
            for k in ks:
                self.loose_index[k].add(node)
        self.entity_forms = {n: fs for n, fs in self.forms.items() if not n.startswith("lit:")}

    def match_nodes(self, text: str) -> set[str]:
        nodes = set(self.form_index.get(norm(text), ()))
        for k in loose_keys(text):
            nodes |= self.loose_index.get(k, set())
        return nodes

    def anchors(self, cq: str) -> set[str]:
        padded = f" {norm(cq)} "
        return {n for n, fs in self.entity_forms.items() if any(f and f" {f} " in padded for f in fs)}

    def score(self, cq: dict) -> dict:
        refs = REF.findall(cq["paragraphs"])
        pids = [self.by_number.get(r) for r in refs]
        found = [p for p in pids if p]
        res = {
            "refs": len(refs),
            "para_found": len(found),
            "para_triples": sum(p in self.para_with_triples for p in found),
            "para_tbox": sum(p in self.para_in_tbox for p in found),
            "cq_exact": norm(cq["cq"]) in self.cq_norm,
        }
        w = words(cq["cq"])
        res["best_jaccard"] = max((jaccard(w, cw) for _, cw in self.cq_words), default=0.0)
        local = [cw for pid, cw in self.cq_words if pid in set(found)]
        res["best_jaccard_cited"] = max((jaccard(w, cw) for cw in local), default=0.0)
        res["cqs_from_cited"] = len(local)
        if cq["type"] != "SELECT":
            return res
        its = items(cq["answer"])
        anchors = self.anchors(cq["cq"])
        found_n = linked_n = 0
        detail = []
        for it in its:
            nodes = self.match_nodes(it)
            link = any((self.neighbors[n] & anchors) - {n} for n in nodes)
            found_n += bool(nodes)
            linked_n += link
            detail.append({"item": it, "found": bool(nodes), "linked": link})
        res.update({"items": len(its), "items_found": found_n, "items_linked": linked_n,
                    "fully_linked": bool(its) and linked_n == len(its), "anchors": len(anchors),
                    "item_detail": detail})
        return res

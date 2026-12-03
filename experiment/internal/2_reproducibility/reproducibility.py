"""E1 (stability and reproducibility) metrics from the run dumps in runs/<document_id>/.

    python3 reproducibility.py > metrics.json

Reads runs/index.tsv for the runs of each document and compares every pair (r0-r1, r0-r2, r1-r2)
on normalized labels, since IRIs and ids are uuid4 and differ between runs.
Normalization: NFKC, lower case, punctuation removed, whitespace collapsed.
"""

import csv
import itertools
import json
import re
import statistics
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs"
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
SPACE = re.compile(r"\s+")


def norm(text: str | None) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return SPACE.sub(" ", PUNCT.sub(" ", text)).strip()


def rows(doc: str, table: str) -> list[dict]:
    with open(RUNS / doc / f"{table}.jsonl") as handle:
        return [json.loads(line) for line in handle]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


class Run:
    """The comparable sets of one run."""

    def __init__(self, doc: str) -> None:
        self.doc = doc
        paragraphs = rows(doc, "paragraph")
        self.stage = {
            "paragraph": {norm(p["text"]) for p in paragraphs},
            "cq": {norm(c["question"]) for c in rows(doc, "cq_product")},
            "triple": {
                (norm(t["subject"]), norm(t["predicate"]), norm(t["object"]))
                for t in rows(doc, "triple_product")
            },
            "concept_triple": {
                (norm(t["subject"]), norm(t["predicate"]), norm(t["object"]))
                for t in rows(doc, "concept_triple")
            },
        }
        self.counts = {"paragraph_rows": len(paragraphs)}
        self.cluster_kind = self.cluster_kinds()
        self.ontology()

    def cluster_kinds(self) -> dict[str, str]:
        """Maps each term cluster's pref (named pref, else its most frequent member) to its kind."""
        members = defaultdict(list)
        for member in rows(self.doc, "concept_cluster_member"):
            members[member["cluster_id"]].append(member)
        named = {name["cluster_id"]: name["pref"] for name in rows(self.doc, "concept_name")}
        kinds = {}
        for row in rows(self.doc, "concept_cluster_kind"):
            cid = row["cluster_id"]
            if cid in named:
                pref = named[cid]
            elif members[cid]:
                pref = max(members[cid], key=lambda m: (m["occurrences"], m["word"]))["word"]
            else:
                continue
            kinds[norm(pref)] = row["kind"]
        return kinds

    def ontology(self) -> None:
        entities = rows(self.doc, "onto_entity")
        properties = rows(self.doc, "onto_property")
        edges = rows(self.doc, "onto_edge")

        def forms(item: dict) -> frozenset[str]:
            return frozenset(
                f for f in (norm(x) for x in [item["pref"], *item["alter"], *item["hidden"]]) if f
            )

        self.entity_pref = {e["entity_id"]: norm(e["pref"]) for e in entities}
        self.entity_forms = {e["entity_id"]: forms(e) for e in entities}
        self.prop_pref = {p["property_id"]: norm(p["pref"]) for p in properties}
        self.prop_forms = {p["property_id"]: forms(p) for p in properties}
        self.entity_kind = {e["entity_id"]: e["kind"] for e in entities}
        # Each element is a tuple of slots; a slot is (pref, forms).
        self.elements: dict[str, list[tuple]] = {
            "class": [], "individual": [], "object_property": [], "datatype_property": [],
            "subclass": [], "assertion": [],
        }
        for e in entities:
            self.elements[e["kind"]].append(((self.entity_pref[e["entity_id"]], forms(e)),))
        for p in properties:
            self.elements[f"{p['property_type']}_property"].append(
                ((self.prop_pref[p["property_id"]], forms(p)),)
            )
        self.parents = defaultdict(set)
        for edge in edges:
            subject = self.entity_slot(edge["subject_entity_id"])
            if edge["relation"] == "subclass_of":
                parent = self.entity_slot(edge["object_entity_id"])
                self.elements["subclass"].append((subject, parent))
                self.parents[subject[0]].add(parent[0])
            else:
                prop = (self.prop_pref[edge["property_id"]], self.prop_forms[edge["property_id"]])
                if edge.get("object_entity_id"):
                    obj = self.entity_slot(edge["object_entity_id"])
                else:
                    text = norm(edge.get("object_text"))
                    obj = (text, frozenset([text]))
                self.elements["assertion"].append((subject, prop, obj))
        self.counts.update({k: len(v) for k, v in self.elements.items()})
        self.counts.update({f"{k}_distinct": len(pref_set(v)) for k, v in self.elements.items()})
        self.classes = {el[0][0] for el in self.elements["class"]}

    def entity_slot(self, entity_id: str) -> tuple[str, frozenset[str]]:
        return self.entity_pref[entity_id], self.entity_forms[entity_id]


def pref_set(elements: list[tuple]) -> set[tuple]:
    return {tuple(slot[0] for slot in el) for el in elements}


def match_share_pref(a: list[tuple], b: list[tuple]) -> float:
    """Share of a's distinct elements (by pref) that b also has."""
    sa, sb = pref_set(a), pref_set(b)
    return len(sa & sb) / len(sa) if sa else 1.0


def match_share_forms(a: list[tuple], b: list[tuple]) -> float:
    """Share of a's distinct elements with a b element whose every slot shares a surface form."""
    if not a:
        return 1.0
    width = len(a[0])
    # Index b: for slot 0, form -> element indexes; others checked per candidate.
    index = defaultdict(set)
    for i, el in enumerate(b):
        for form in el[0][1]:
            index[form].add(i)
    seen, hit = set(), 0
    for el in a:
        key = tuple(slot[0] for slot in el)
        if key in seen:
            continue
        seen.add(key)
        candidates = set().union(*(index.get(f, set()) for f in el[0][1])) if el[0][1] else set()
        if any(all(el[k][1] & b[i][k][1] for k in range(1, width)) for i in candidates):
            hit += 1
    return hit / len(seen)


def pair_metrics(x: Run, y: Run) -> dict[str, float]:
    out = {}
    for name in x.stage:
        out[f"{name}.jaccard"] = jaccard(x.stage[name], y.stage[name])
    common = x.cluster_kind.keys() & y.cluster_kind.keys()
    out["cluster_kind.agreement"] = (
        sum(x.cluster_kind[k] == y.cluster_kind[k] for k in common) / len(common) if common else 1.0
    )
    out["cluster_kind.common_share"] = len(common) / len(x.cluster_kind.keys() | y.cluster_kind.keys())
    for name in x.elements:
        a, b = x.elements[name], y.elements[name]
        out[f"{name}.jaccard_pref"] = jaccard(pref_set(a), pref_set(b))
        # Match Share is directional; report the mean of both directions.
        out[f"{name}.match_pref"] = (match_share_pref(a, b) + match_share_pref(b, a)) / 2
        out[f"{name}.match_forms"] = (match_share_forms(a, b) + match_share_forms(b, a)) / 2
        out[f"{name}.label_drift"] = out[f"{name}.match_forms"] - out[f"{name}.match_pref"]
    return out


def summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    by_slug = defaultdict(dict)
    with open(RUNS / "index.tsv") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["status"] == "done":
                by_slug[row["slug"]][int(row["run"])] = row["document_id"]
    result = {}
    for slug, docs in by_slug.items():
        print(f"{slug}: loading {len(docs)} runs", file=sys.stderr)
        runs = {r: Run(doc) for r, doc in sorted(docs.items())}
        pairs = {}
        for i, j in itertools.combinations(sorted(runs), 2):
            pairs[f"r{i}-r{j}"] = pair_metrics(runs[i], runs[j])
            print(f"  r{i}-r{j} done", file=sys.stderr)
        keys = next(iter(pairs.values())).keys()
        class_sets = [run.classes for run in runs.values()]
        union = set().union(*class_sets)
        core = set.intersection(*class_sets)
        once = {c for c in union if sum(c in s for s in class_sets) == 1}
        # Children present in every run whose parent set is the same in every run.
        children = set.intersection(*(set(run.parents) for run in runs.values()))
        same_parents = [
            c for c in children if len({frozenset(run.parents[c]) for run in runs.values()}) == 1
        ]
        result[slug] = {
            "documents": {f"r{r}": run.doc for r, run in runs.items()},
            "counts": {
                f"r{r}": {**run.counts, **{f"{k}_set": len(v) for k, v in run.stage.items()},
                          "cluster_kind_prefs": len(run.cluster_kind)}
                for r, run in runs.items()
            },
            "pairs": pairs,
            "summary": {k: summary([p[k] for p in pairs.values()]) for k in keys},
            "class_core": {
                "union": len(union), "all_runs": len(core), "one_run": len(once),
                "all_runs_share": len(core) / len(union) if union else 0.0,
                "one_run_share": len(once) / len(union) if union else 0.0,
            },
            "parent_agreement": {
                "children_in_all_runs": len(children), "same_parents": len(same_parents),
                "share": len(same_parents) / len(children) if children else 0.0,
            },
        }
    json.dump(result, sys.stdout, indent=1, ensure_ascii=False)
    if len(sys.argv) > 2 and sys.argv[1] == "--rows":
        write_rows(result, Path(sys.argv[2]))


LEVEL = {"paragraph": "stage", "cq": "stage", "triple": "stage", "concept_triple": "stage",
         "cluster_kind": "stage"}


def write_rows(result: dict, out: Path) -> None:
    """Writes the page's datasets as {rows, meta} JSON, meta holding this file's own code."""
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()
    meta = [{"label": "reproducibility.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": "experiment/runs/<document_id>/*.jsonl (runs/index.tsv)"}]
    summary, vocab, counts = [], [], []
    for doc, data in result.items():
        for key, stats in data["summary"].items():
            element, measure = key.split(".")
            pairs = {p.replace("-", "_"): round(v[key], 4) for p, v in data["pairs"].items()}
            summary.append({
                "doc": doc, "level": LEVEL.get(element, "final"), "element": element,
                "measure": measure, "mean": round(stats["mean"], 4), "sd": round(stats["sd"], 4),
                "min": round(stats["min"], 4), "max": round(stats["max"], 4), **pairs,
            })
        core, parents = data["class_core"], data["parent_agreement"]
        vocab.append({
            "doc": doc, "classes_union": core["union"], "classes_all_runs": core["all_runs"],
            "classes_one_run": core["one_run"], "all_runs_share": round(core["all_runs_share"], 4),
            "one_run_share": round(core["one_run_share"], 4),
            "children_in_all_runs": parents["children_in_all_runs"],
            "same_parents": parents["same_parents"], "parent_share": round(parents["share"], 4),
        })
        for run, c in data["counts"].items():
            counts.append({
                "doc": doc, "run": run, "document_id": data["documents"][run],
                "paragraphs": c["paragraph_rows"], "cqs": c["cq_set"], "triples": c["triple_set"],
                "concept_triples": c["concept_triple_set"], "classes": c["class"],
                "individuals": c["individual"], "object_properties": c["object_property"],
                "datatype_properties": c["datatype_property"], "subclass": c["subclass"],
                "assertions": c["assertion"],
            })
    for name, rows_ in (("summary", summary), ("vocab", vocab), ("counts", counts)):
        (out / f"{name}.json").write_text(json.dumps({"rows": rows_, "meta": meta}, ensure_ascii=False))


if __name__ == "__main__":
    main()

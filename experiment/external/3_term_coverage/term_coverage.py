"""E2 (coverage) metrics from the run dumps in runs/<document_id>/.

    python3 term_coverage.py            # writes metrics.json and summary.md

For IPB, ADRP and ADP (every run in runs/index.tsv), measures how much of the manual's own
glossary, abbreviation list and index the ontology labels cover. No model calls; reads dumps only.

Gold: ontology-experiment/corpus/<slug>/{glossary.csv,index.csv}
  - glossary.csv rows with entry_type=term   -> glossary terms
  - glossary.csv rows with entry_type=abbreviation -> abbreviations (short form `term`,
    long form `definition`; matched if either matches)
  - index.csv distinct `term` values (= level-1 headwords; level-2 rows repeat the headword in
    `term`) -> index headwords. Variants of a headword: the headword itself, the headword with
    parentheticals removed, an acronym in parentheses ("air defense artillery (ADA)" -> "ADA"),
    the inverted form of "X, Y" ("action, developing" -> "developing action"), and every
    cross-reference target in a level-1 row ("See battlefield function." -> "battlefield function").
    A headword is covered if any variant matches.

Ontology surface forms: labels of classes and individuals (onto_entity) and properties
(onto_property). PREF uses `pref` only; ALL uses pref + alter + hidden.

Matching (deterministic, lower bound): NFKC -> lower case -> punctuation removed -> whitespace
collapsed (the same `norm` as reproducibility.py). No stemming, plural folding or synonyms.

Paragraph ratios: paragraphs with >=1 cq_product, with >=1 triple_product, and reached from a
snapshot element via onto_{entity,property,edge}_source -> triple_product -> paragraph.

Miss analysis (on items missed by the strict match), first rule that applies wins:
  1. code: publication code or staff designation. The short form (abbreviation) or the term
     matches PUBLICATION or STAFF below (ADP, ADRP, ATP, FM, JP, ..., G-2, S-3, J-2X, ...).
  2. spelling: matches under the loose key, i.e. a different spelling of something the ontology
     has. Loose key: parentheticals dropped, strict norm, articles (a, an, the) dropped, words
     joined (so "counter-attack", "counter attack" and "counterattack" agree), each word folded by
     the suffix rules in `fold` (plural -s/-es/-ies, -ing, -ed; nothing else), and
     compared both in order and as a sorted word bag (word order / inversion).
  3. missing: everything else (not extracted at all, as far as a string rule can tell).
"""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
from textnorm import fold, loose_keys, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
CORPUS = ROOT / "external" / "data" / "corpus"  # glossary.csv, index.csv copied from ontology-experiment/corpus
OUT = HERE
DOCS = ["IPB", "ADRP", "ADP"]

PAREN = re.compile(r"\s*\([^)]*\)")
ACRONYM_IN_PAREN = re.compile(r"\(([A-Z][A-Z0-9&/\-]{1,})\)")
PUBLICATION = re.compile(
    r"^(ADP|ADRP|ATP|ATTP|FM|JP|TC|AR|TM|GTA|STP|DA|DA PAM|DOD|DODD|DODI|CJCS|CJCSI|CJCSM|AJP)"
    r"(\s*[\d\-.]+.*)?$")
STAFF = re.compile(r"^[GSJC]-?\d+[A-Z]*$")


def rows(doc: str, table: str) -> list[dict]:
    with open(RUNS / doc / f"{table}.jsonl") as handle:
        return [json.loads(line) for line in handle]


# ---------- gold ----------

def gold(slug: str) -> dict[str, list[dict]]:
    """Returns {category: [{"item": str, "variants": [raw strings], "code": bool}]}."""
    with open(CORPUS / slug / "glossary.csv", encoding="utf-8-sig") as handle:
        glossary = list(csv.DictReader(handle))
    with open(CORPUS / slug / "index.csv", encoding="utf-8-sig") as handle:
        index = list(csv.DictReader(handle))

    out: dict[str, dict[str, dict]] = {"glossary_term": {}, "abbreviation": {}, "index": {}}
    for r in glossary:
        term = r["term"].strip()
        if r["entry_type"] == "abbreviation":
            key = norm(term)
            if key and key not in out["abbreviation"]:
                out["abbreviation"][key] = {
                    "item": f"{term} = {r['definition'].strip()}",
                    "variants": [term, r["definition"].strip()],
                    "code": bool(PUBLICATION.match(term) or STAFF.match(term)),
                }
        else:
            key = norm(term)
            if key and key not in out["glossary_term"]:
                out["glossary_term"][key] = {
                    "item": term, "variants": [term],
                    "code": bool(PUBLICATION.match(term.lstrip("*")) or STAFF.match(term)),
                }

    for r in index:
        term = r["term"].strip()
        key = norm(term)
        if not key:
            continue
        entry = out["index"].setdefault(key, {"item": term, "variants": set(), "code": False})
        entry["variants"].update(index_variants(term))
        if r["level"] == "1" and r["reference"].strip().lower().startswith("see"):
            entry["variants"].update(reference_targets(r["reference"]))
        bare = PAREN.sub("", term).strip()
        entry["code"] = entry["code"] or bool(PUBLICATION.match(bare) or STAFF.match(bare))
    for entry in out["index"].values():
        entry["variants"] = sorted(entry["variants"])
    return {k: list(v.values()) for k, v in out.items()}


def index_variants(term: str) -> set[str]:
    variants = {term}
    bare = PAREN.sub("", term).strip()
    variants.add(bare)
    variants.update(ACRONYM_IN_PAREN.findall(term))
    if ", " in bare:
        head, _, rest = bare.partition(", ")
        variants.add(f"{rest} {head}")
    return {v for v in variants if v.strip()}


def reference_targets(reference: str) -> set[str]:
    text = re.sub(r"^\s*see(\s+also)?\s+", "", reference.strip(), flags=re.I).rstrip(". ")
    targets = set()
    for seg in text.split(";"):
        seg = seg.strip()
        if seg:
            targets.add(seg)
            targets.add(seg.split(",")[0].strip())
    return targets


# ---------- runs ----------

class Run:
    def __init__(self, doc: str) -> None:
        entities = rows(doc, "onto_entity")
        properties = rows(doc, "onto_property")
        items = entities + properties
        self.pref = {norm(x["pref"]) for x in items} - {""}
        self.all = {norm(f) for x in items for f in [x["pref"], *x["alter"], *x["hidden"]]} - {""}
        self.loose_pref = set().union(*(loose_keys(x["pref"]) for x in items))
        self.loose_all = set().union(
            *(loose_keys(f) for x in items for f in [x["pref"], *x["alter"], *x["hidden"]]))

        paragraphs = {p["paragraph_id"] for p in rows(doc, "paragraph")}
        triple_para = {t["triple_id"]: t["paragraph_id"] for t in rows(doc, "triple_product")}
        cq_paras = {c["paragraph_id"] for c in rows(doc, "cq_product")}
        tbox_paras = {
            triple_para[s["triple_id"]]
            for table in ("onto_entity_source", "onto_property_source", "onto_edge_source")
            for s in rows(doc, table) if s["triple_id"] in triple_para
        }
        n = len(paragraphs)
        self.paragraphs = {
            "paragraphs": n,
            "cq_paragraph_ratio": len(cq_paras & paragraphs) / n,
            "triple_paragraph_ratio": len(set(triple_para.values()) & paragraphs) / n,
            "tbox_paragraph_ratio": len(tbox_paras & paragraphs) / n,
        }
        self.n_entities, self.n_properties = len(entities), len(properties)


def covered(entry: dict, forms: set[str]) -> bool:
    return any(norm(v) in forms for v in entry["variants"])


def loosely_covered(entry: dict, keys: set[str]) -> bool:
    return any(loose_keys(v) & keys for v in entry["variants"])


def classify(entry: dict, loose: set[str]) -> str:
    if entry["code"]:
        return "code"
    if loosely_covered(entry, loose):
        return "spelling"
    return "missing"


def run_metrics(run: Run, gold_items: dict[str, list[dict]]) -> tuple[dict, dict]:
    metrics: dict = dict(run.paragraphs)
    misses: dict = {}
    for cat, entries in gold_items.items():
        for mode, forms, loose in (("pref", run.pref, run.loose_pref), ("all", run.all, run.loose_all)):
            hit = [e for e in entries if covered(e, forms)]
            missed = [e for e in entries if not covered(e, forms)]
            metrics[f"{cat}.{mode}.coverage"] = len(hit) / len(entries) if entries else None
            metrics[f"{cat}.{mode}.covered"] = len(hit)
            buckets = defaultdict(list)
            for e in missed:
                buckets[classify(e, loose)].append(e["item"])
            for b in ("code", "spelling", "missing"):
                metrics[f"{cat}.{mode}.miss_{b}"] = len(buckets[b])
            # coverage if the deterministic "spelling" misses were counted (upper reference)
            metrics[f"{cat}.{mode}.coverage_loose"] = (
                (len(hit) + len(buckets["spelling"])) / len(entries) if entries else None)
            misses[f"{cat}.{mode}"] = {b: sorted(v) for b, v in buckets.items()}
    metrics["entities"], metrics["properties"] = run.n_entities, run.n_properties
    return metrics, misses


def summary(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)}


def main() -> None:
    with open(RUNS / "index.tsv") as handle:
        index = [r for r in csv.DictReader(handle, delimiter="\t") if r["slug"] in DOCS]
    result: dict = {"documents": {}}
    for slug in DOCS:
        gold_items = gold(slug)
        sizes = {k: len(v) for k, v in gold_items.items()}
        runs = sorted((r for r in index if r["slug"] == slug), key=lambda r: int(r["run"]))
        per_run, r0_misses = {}, None
        for r in runs:
            m, misses = run_metrics(Run(r["document_id"]), gold_items)
            per_run[f"r{r['run']}"] = {"document_id": r["document_id"], **m}
            if r["run"] == "0":
                r0_misses = misses
        keys = [k for k, v in next(iter(per_run.values())).items() if isinstance(v, (int, float))]
        result["documents"][slug] = {
            "gold_sizes": sizes,
            "gold_code_items": {k: sum(e["code"] for e in v) for k, v in gold_items.items()},
            "runs": per_run,
            "summary": {k: summary([per_run[r][k] for r in per_run]) for k in keys
                        if all(per_run[r][k] is not None for r in per_run)},
            "r0_misses": r0_misses,
        }
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    (OUT / "summary.md").write_text(render(result))
    sys.stdout.write(render(result))


def render(result: dict) -> str:
    lines = ["# E2 coverage (runs in runs/index.tsv; r0 value, r0-r2 mean [min-max])", ""]
    lines += ["| doc | gold | n | PREF r0 | PREF mean [range] | ALL r0 | ALL mean [range] | ALL loose r0 "
              "| r0 ALL misses: code / spelling / missing |", "|---|---|---|---|---|---|---|---|---|"]
    for slug, d in result["documents"].items():
        r0, s = d["runs"]["r0"], d["summary"]
        for cat in ("glossary_term", "abbreviation", "index"):
            cell = []
            for mode in ("pref", "all"):
                k = f"{cat}.{mode}.coverage"
                cell += [f"{r0[k]:.3f}", f"{s[k]['mean']:.3f} [{s[k]['min']:.3f}-{s[k]['max']:.3f}]"]
            ms = " / ".join(str(r0[f"{cat}.all.miss_{b}"]) for b in ("code", "spelling", "missing"))
            lines.append(f"| {slug} | {cat} | {d['gold_sizes'][cat]} | {' | '.join(cell)} | "
                         f"{r0[f'{cat}.all.coverage_loose']:.3f} | {ms} |")
    lines += ["", "| doc | paragraphs | CQ para r0 (mean) | triple para r0 (mean) | TBox para r0 (mean) |",
              "|---|---|---|---|---|"]
    for slug, d in result["documents"].items():
        r0, s = d["runs"]["r0"], d["summary"]
        cells = [f"{r0[k]:.3f} ({s[k]['mean']:.3f})" for k in
                 ("cq_paragraph_ratio", "triple_paragraph_ratio", "tbox_paragraph_ratio")]
        lines.append(f"| {slug} | {r0['paragraphs']} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

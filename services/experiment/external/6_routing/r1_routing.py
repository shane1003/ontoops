"""외부-6 R1: routing accuracy. Does a CQ's own words pick out the document graph it came from?

    R=../ontorouter
    uv run --project $R python r1_routing.py            # all sets, r0..r2
    uv run --project $R python r1_routing.py --limit 50 # smoke test

No model is called. The exact tier is the strict one (StrictRouter: no plural folding). For each run number r a store holds the five r graphs (IPB, ADRP, ADP, sen,
equi; TBox + ABox). Each question is normalized with ontorouter's normalize_term, split into words
(edge punctuation stripped), and every 1-6 word n-gram is looked up. A graph's score is the number
of distinct n-grams that hit it. Conditions:

  exact    an n-gram hits a graph when the exact tier returns a pointer in it
  lexical  as exact; an n-gram with no exact pointer anywhere falls back to the lexical channel
  anchor   baseline: ipb_sparql's anchor rule (textnorm.norm label of an owl:Class or
           owl:NamedIndividual occurring in the normed question as whole words); score = distinct
           matched labels

Auxiliary conditions (large graphs win on generic words, and the lexical channel suggests for
function words such as "the" -> "them"):

  lexical4      as lexical, but the fallback only for n-grams of 4 characters or more
  <c>_idf       for exact, lexical4 and anchor: a matched string weighs log(5 / df), df = the number
                of documents it matched in that condition; a string matching all five weighs 0

top1: the gold document has the single highest score (> 0); a tie is wrong. recall@2: fewer than
two graphs score strictly higher than gold, and gold scores > 0. none: every graph scores 0.

CQ sets (gold = the document the CQ came from):
  ours   runs/<doc>/cq_product.jsonl of run r, all five documents
  gold   sen and equi gold CQs (sparql_loop.GOLD), the same rows asked of every r
  ipb    the 98 external IPB CQs (external/data/ipb_cq_external.tsv)

Output: runs/external/6_routing/r1/<set>-r<r>.jsonl (one row per CQ: per-condition scores) and
external/6_routing/r1_metrics.json.

Options (defaults keep the behaviour above):
  --index PATH   runs index to read (default runs/index.tsv); run directories sit beside it
  --pool domain  one store per domain pool (POOLS: defense IPB/ADRP/ADP, insurance sen/equi); a CQ is
                 routed and judged only among its own pool's graphs, and idf uses log(pool size / df)
  --tag T        outputs go to runs/external/6_routing/T/r1/ and external/6_routing/r1_metrics_T.json
"""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from ontorouter.routing import Options, Outcome, Router, Suggestion, best_per_pointer
from ontorouter.store import TtlStore, normalize_term
from rdflib import OWL, RDF, SKOS, Graph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "external" / "6_routing" / "r1"
GOLD = ROOT / "external" / "data" / "cq_generator.jsonl"  # copy of ontoops-experiment-v1-5 data/life-insurance-synthetic/v1/gold
IPB_TSV = ROOT / "external" / "data" / "ipb_cq_external.tsv"
DOCS = ["IPB", "ADRP", "ADP", "sen", "equi"]
POOLS = {"all": [DOCS], "domain": [["IPB", "ADRP", "ADP"], ["sen", "equi"]]}
MAX_N = 6
EDGE = re.compile(r"^[^\w]+|[^\w.]+$")
MAIN = ["exact", "lexical", "anchor"]
AUX = ["lexical4", "exact_idf", "lexical4_idf", "anchor_idf"]
CONDITIONS = MAIN + AUX
MIN_LEXICAL_CHARS = 4
sys.path.insert(0, str(ROOT / "lib"))
from textnorm import norm  # noqa: E402


def run_dirs(index: Path = RUNS / "index.tsv") -> dict[tuple[str, int], Path]:
    with open(index, encoding="utf-8") as f:
        return {(r["slug"], int(r["run"])): index.parent / r["document_id"]
                for r in csv.DictReader(f, delimiter="\t") if r["status"] == "done"}


def snapshot_files(run_dir: Path) -> list[Path]:
    return sorted([*run_dir.glob("*.tbox.ttl"), *run_dir.glob("*.abox.ttl")])


def load_sets(dirs: dict, r: int) -> dict[str, list[dict]]:
    ours = []
    for doc in DOCS:
        with open(dirs[(doc, r)] / "cq_product.jsonl", encoding="utf-8") as f:
            ours += [{"key": c["cq_id"], "doc": doc, "question": c["question"]} for c in map(json.loads, f)]
    gold = []
    for i, line in enumerate(GOLD.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        gold.append({"key": f"{row['document']}-{row['page']}-{row['index']}-{i}",
                     "doc": row["document"].removesuffix(".pdf"), "question": row["question"]})
    with open(IPB_TSV, encoding="utf-8") as f:
        ipb = [{"key": row["id"], "doc": "IPB", "question": row["cq"]} for row in csv.DictReader(f, delimiter="\t")]
    return {"ours": ours, "gold": gold, "ipb": ipb}


def ngrams(question: str) -> set[str]:
    words = [w for w in (EDGE.sub("", t) for t in normalize_term(question).split(" ")) if w]
    return {" ".join(words[i:i + n]) for n in range(1, MAX_N + 1) for i in range(len(words) - n + 1)}


class Anchors:
    """The ipb_sparql anchor rule, per graph: the label forms of classes and individuals."""

    def __init__(self, files_by_doc: dict[str, list[Path]]) -> None:
        self.forms: dict[str, set[str]] = {}
        for doc, files in files_by_doc.items():
            g = Graph()
            for path in files:
                g.parse(path, format="turtle")
            entities = {s for s, o in g.subject_objects(RDF.type) if o in (OWL.Class, OWL.NamedIndividual)}
            self.forms[doc] = {f for s in entities for p in (SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel)
                               for o in g.objects(s, p) if (f := norm(str(o)))}

    def matched(self, question: str) -> dict[str, set[str]]:
        padded = f" {norm(question)} "
        return {doc: {f for f in forms if f" {f} " in padded} for doc, forms in self.forms.items()}


class StrictRouter(Router):
    """Router whose results skip plural folding: the strict exact tier R1 and R2 are measured with."""

    def lookup(self, term: str, options: Options | None = None) -> Outcome:
        options = options or self.defaults
        key = normalize_term(term)
        results = best_per_pointer(self.store.exact(key))
        if options.tiers == "exact":
            return Outcome(key, results, tiers_executed=["exact"])
        confirmed = {(row.graph_id, row.iri) for row in results}
        suggested = [Suggestion(**vars(row), score=match.score)
                     for match in self.store.nearest(key, options.candidate_keys) if match.score >= options.min_score
                     for row in self.store.exact(match.key)]
        lexical = [s for s in best_per_pointer(suggested) if (s.graph_id, s.iri) not in confirmed]
        return Outcome(key, results, lexical[: options.k], ["exact", "lexical"])


def store_keys(store: TtlStore) -> list[str]:
    """Every distinct normalized label of the store, in load order."""
    return list(store._keys)  # noqa: SLF001


class Lookups:
    """Per-n-gram graph hits, cached: many n-grams recur across questions."""

    def __init__(self, router: Router) -> None:
        self.router = router
        self.cache: dict[str, tuple[set[str], set[str]]] = {}

    def hits(self, gram: str) -> tuple[set[str], set[str]]:
        """Returns (documents hit by the exact tier, documents hit by the lexical fallback)."""
        if gram not in self.cache:
            out = self.router.lookup(gram, Options(k=5, tiers="lexical"))
            exact = {e.graph_id.split("/")[0] for e in out.results}
            lexical = set() if exact else {e.graph_id.split("/")[0] for e in out.lexical}
            self.cache[gram] = (exact, lexical)
        return self.cache[gram]

    def matched(self, question: str) -> dict[str, dict[str, set[str]]]:
        """Per condition, the n-grams that hit each document."""
        out: dict[str, dict[str, set[str]]] = {c: defaultdict(set) for c in ("exact", "lexical", "lexical4")}
        for gram in ngrams(question):
            e, lx = self.hits(gram)
            for doc in e:
                for c in out:
                    out[c][doc].add(gram)
            for doc in lx:
                out["lexical"][doc].add(gram)
                if len(gram) >= MIN_LEXICAL_CHARS:
                    out["lexical4"][doc].add(gram)
        return out


def count(matched: dict[str, set[str]]) -> dict[str, float]:
    return {doc: len(grams) for doc, grams in matched.items()}


def idf(matched: dict[str, set[str]], n: int = len(DOCS)) -> dict[str, float]:
    df: dict[str, int] = defaultdict(int)
    for grams in matched.values():
        for g in grams:
            df[g] += 1
    return {doc: sum(math.log(n / df[g]) for g in grams) for doc, grams in matched.items()}


def judge(scores: dict[str, float], gold: str, docs: list[str] = DOCS) -> dict:
    full = {doc: scores.get(doc, 0) for doc in docs}
    g = full[gold]
    higher = sum(v > g for v in full.values())
    ties = sum(v == g for d, v in full.items() if d != gold)
    return {"top1": g > 0 and higher == 0 and ties == 0, "recall2": g > 0 and higher < 2,
            "tie": g > 0 and higher == 0 and ties > 0, "none": max(full.values()) == 0}


def summarize(rows: list[dict]) -> dict:
    out = {"cqs": len(rows)}
    for c in CONDITIONS:
        for m in ("top1", "recall2", "tie", "none"):
            out[f"{c}.{m}"] = round(sum(r[c][m] for r in rows) / len(rows), 4) if rows else None
    return out


def where_insurance_goes(rows: list[dict]) -> dict:
    """For sen/equi CQs, per condition: where the single or shared top score lands."""
    out = {}
    for c in CONDITIONS:
        kinds: dict[str, int] = defaultdict(int)
        rows_ = [r for r in rows if r["doc"] in ("sen", "equi")]
        for r in rows_:
            sc = {d: r["scores"][c].get(d, 0) for d in DOCS}
            mx = max(sc.values())
            top = {d for d in DOCS if sc[d] == mx}
            other = {"sen": "equi", "equi": "sen"}[r["doc"]]
            if mx == 0:
                kinds["none"] += 1
            elif top == {r["doc"]}:
                kinds["correct"] += 1
            elif r["doc"] in top:
                kinds["tie_with_gold"] += 1
            elif top <= {"IPB", "ADRP", "ADP"}:
                kinds["military_only"] += 1
            elif top == {other}:
                kinds["other_insurance"] += 1
            else:
                kinds["other_insurance_and_military"] += 1
        out[c] = {k: round(v / len(rows_), 4) for k, v in kinds.items()} if rows_ else {}
    return out


def router_version() -> dict:
    repo = Path(sys.modules["ontorouter"].__file__).resolve().parents[3]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "ontorouter"], capture_output=True, text=True)
    return {"repo": str(repo), "commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip())}


def add_args(p: argparse.ArgumentParser) -> None:
    """--index, --pool and --tag, shared by r1, r2 and r4."""
    p.add_argument("--index", type=Path, default=RUNS / "index.tsv", help="runs index (dirs beside it)")
    p.add_argument("--pool", choices=list(POOLS), default="all", help="one store, or one per domain")
    p.add_argument("--tag", help="suffix for outputs: runs/external/6_routing/<tag>/, *_metrics_<tag>.json")


def outputs(name: str, tag: str | None) -> tuple[Path, Path]:
    """(jsonl directory, metrics file) for experiment `name` (r1, r2, r4)."""
    if not tag:
        return OUT.parent / name, HERE / f"{name}_metrics.json"
    return OUT.parent / tag / name, HERE / f"{name}_metrics_{tag}.json"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--limit", type=int, help="first N CQs of each set (smoke test)")
    add_args(p)
    a = p.parse_args()
    dirs = run_dirs(a.index)
    out_dir, metrics_file = outputs("r1", a.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"router": router_version(), "index": str(a.index), "pool": a.pool, "runs": {}}
    for r in a.runs:
        by_doc_pool = {}  # doc -> (lookups, anchors, pool docs)
        for pool in POOLS[a.pool]:
            files_by_doc = {doc: snapshot_files(dirs[(doc, r)]) for doc in pool}
            store = TtlStore([f for files in files_by_doc.values() for f in files])
            ctx = (Lookups(StrictRouter(store, Options())), Anchors(files_by_doc), pool)
            by_doc_pool |= {doc: ctx for doc in pool}
            print(f"r{r} {pool}: {len(store.files)} files, {store.key_count} keys", file=sys.stderr)
        for name, cqs in load_sets(dirs, r).items():
            cqs = cqs[:a.limit] if a.limit else cqs
            rows = []
            for cq in cqs:
                lookups, anchors, pool = by_doc_pool[cq["doc"]]
                m = {**lookups.matched(cq["question"]), "anchor": anchors.matched(cq["question"])}
                scores = {c: count(m[c]) for c in ("exact", "lexical", "lexical4", "anchor")}
                scores |= {f"{c}_idf": idf(m[c], len(pool)) for c in ("exact", "lexical4", "anchor")}
                scores = {c: {d: round(v, 4) for d, v in sc.items() if v} for c, sc in scores.items()}
                rows.append({**cq, "scores": scores, **{c: judge(scores[c], cq["doc"], pool) for c in CONDITIONS}})
            with open(out_dir / f"{name}-r{r}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            by_doc = defaultdict(list)
            for row in rows:
                by_doc[row["doc"]].append(row)
            metrics["runs"].setdefault(f"r{r}", {})[name] = {
                "all": summarize(rows), "by_doc": {d: summarize(v) for d, v in sorted(by_doc.items())},
                "insurance_top": where_insurance_goes(rows)}
            s = summarize(rows)
            print(f"  {name}: {len(rows)} cqs  top1 " + " ".join(f"{c} {s[c + '.top1']}" for c in CONDITIONS),
                  file=sys.stderr)
    if not a.limit:
        metrics_file.write_text(json.dumps(metrics, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""외부-6 R5: incremental attachment. Graphs are added to the router one manual at a time, none rebuilt.

    R=../ontorouter
    uv run --project $R --with python-dotenv python r5_incremental.py   # 6차 r0..r2 (runs/index.tsv)

No model is called. Stages (defense pool, attachment order IPB -> ADRP -> ADP):

  S1 {IPB}   S2 {IPB, ADRP}   S3 {IPB, ADRP, ADP}

Each stage loads a new TtlStore from the stage's TTL files as they are on disk: the IPB files are the
same bytes at every stage (checked by sha256), nothing is re-indexed or re-labelled. Per stage:

  integrity     against S1, for IPB: file hashes, the set of IRIs typed in its TTL, its rdfs:subClassOf
                pairs, and its router pointers {(normalized key, IRI, label form)} in the store's exact
                index. changed = |S1 xor Sk| / |S1| (0 when attaching leaves IPB untouched)
  terms (R4)    every manual in the stage: the 외부-3 gold terms (glossary, abbreviation, index; codes
                left out as in R4) looked up with the fold tier; exact_own, exact_only_own, with_lexical
  questions(R1) every manual in the stage: its own CQs (cq_product of run r) and, for IPB, the 98
                external CQs, scored as in r1_routing among the stage's graphs. top1 at S1 is whether the
                one graph is hit at all; idf conditions are undefined with one graph (log(1/1) = 0) and
                left out at S1. interference = IPB top1 at Sk - IPB top1 at S2 for idf conditions, at S1 otherwise

S3 is the defense pool of the 6th round, so its numbers must equal r1_metrics_r6_pool.json and
r4_metrics_r6_pool.json; the script asserts that. Output: runs/external/6_routing/r5/r<r>-S<k>.jsonl
and external/6_routing/r5_metrics.json.
"""

import hashlib
import json
import sys
from pathlib import Path

from ontorouter.routing import Options, Router
from ontorouter.store import TtlStore
from rdflib import OWL, RDF, RDFS, Graph

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "3_term_coverage"))
from r1_routing import (CONDITIONS, RUNS, Anchors, Lookups, StrictRouter, count, idf, judge, load_sets, router_version,  # noqa: E402
                        run_dirs, snapshot_files, store_keys, summarize)
from r4_terms import CATEGORIES, route  # noqa: E402
from term_coverage import gold  # noqa: E402

STAGES = [["IPB"], ["IPB", "ADRP"], ["IPB", "ADRP", "ADP"]]
OUT = RUNS / "external" / "6_routing" / "r5"
IDF = [c for c in CONDITIONS if c.endswith("_idf")]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ipb_state(files: list[Path], store: TtlStore) -> dict[str, set]:
    g = Graph()
    for f in files:
        g.parse(f, format="turtle")
    return {"files": {(f.name, sha(f)) for f in files},
            "iris": {str(s) for s, o in g.subject_objects(RDF.type) if o in (OWL.Class, OWL.NamedIndividual, OWL.ObjectProperty, OWL.DatatypeProperty)},
            "subclass": {(str(s), str(o)) for s, o in g.subject_objects(RDFS.subClassOf)},
            "pointers": {(k, row.iri, row.label_form) for k in store_keys(store) for row in store.exact(k)
                         if row.graph_id.split("/")[0] == "IPB"}}


def changed(base: set, now: set) -> float:
    return round(len(base ^ now) / len(base), 6) if base else 0.0


def terms(router: Router, manuals: list[str], golds: dict) -> tuple[list[dict], dict]:
    rows = []
    for m in manuals:
        for cat in CATEGORIES:
            for item in golds[m][cat]:
                if item["code"]:
                    continue
                exact, lexical = route(router, item["variants"])
                rows.append({"manual": m, "category": cat, "item": item["item"], "exact": sorted(exact),
                             "exact_own": m in exact, "exact_only_own": exact == {m}, "with_lexical": m in exact | lexical})
    rate = lambda sel, k: round(sum(r[k] for r in sel) / len(sel), 4) if sel else None  # noqa: E731
    out = {}
    for m in manuals:
        out[m] = {cat: {"items": len(sel), **{k: rate(sel, k) for k in ("exact_own", "exact_only_own", "with_lexical")}}
                  for cat in CATEGORIES if (sel := [r for r in rows if r["manual"] == m and r["category"] == cat])}
    return rows, out


def questions(store: TtlStore, files_by_doc: dict, sets: dict, docs: list[str]) -> tuple[list[dict], dict]:
    lookups, anchors = Lookups(StrictRouter(store, Options())), Anchors(files_by_doc)
    rows = []
    for name in ("ours", "ipb"):
        for cq in sets[name]:
            if cq["doc"] not in docs:
                continue
            m = {**lookups.matched(cq["question"]), "anchor": anchors.matched(cq["question"])}
            sc = {c: count(m[c]) for c in ("exact", "lexical", "lexical4", "anchor")}
            sc |= {f"{c}_idf": idf(m[c], len(docs)) for c in ("exact", "lexical4", "anchor")}
            sc = {c: {d: round(v, 4) for d, v in s.items() if v} for c, s in sc.items()}
            rows.append({**cq, "set": name, "scores": sc, **{c: judge(sc[c], cq["doc"], docs) for c in CONDITIONS}})
    out = {name: {d: summarize([r for r in rows if r["set"] == name and r["doc"] == d]) for d in docs
                  if any(r["set"] == name and r["doc"] == d for r in rows)} for name in ("ours", "ipb")}
    if len(docs) == 1:  # idf is log(1/1) = 0 for every string: undefined, not a measured 0
        for per_doc in out.values():
            for s in per_doc.values():
                for c in IDF:
                    for k in list(s):
                        if k.startswith(c + "."):
                            s[k] = None
    return rows, out


def check_convergence(metrics: dict) -> list[str]:
    """S3 must equal the 6th-round defense-pool R1 and R4 numbers."""
    r1 = json.loads((HERE / "r1_metrics_r6_pool.json").read_text())["runs"]
    r4 = json.loads((HERE / "r4_metrics_r6_pool.json").read_text())["runs"]
    bad = []
    for r, stages in metrics["runs"].items():
        s3 = stages["S3"]
        for name in ("ours", "ipb"):
            for d, s in s3["questions"][name].items():
                ref = r1[r][name]["by_doc"][d]
                bad += [f"{r} R1 {name} {d} {k}: {s[k]} != {ref[k]}" for k in s if k != "cqs" and s[k] != ref[k]]
        for m, cats in s3["terms"].items():
            for cat, s in cats.items():
                ref = r4[r][m][cat]
                bad += [f"{r} R4 {m} {cat} {k}" for k in ("exact_own", "exact_only_own", "with_lexical") if s[k] != ref[f"fold.{k}"]]
    return bad


def main() -> None:
    dirs = run_dirs()
    golds = {m: gold(m) for m in ("IPB", "ADRP", "ADP")}
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {"router": router_version(), "index": str(RUNS / "index.tsv"), "stages": STAGES, "runs": {}}
    for r in range(3):
        sets, base = load_sets(dirs, r), None
        for k, docs in enumerate(STAGES, 1):
            files_by_doc = {d: snapshot_files(dirs[(d, r)]) for d in docs}
            store = TtlStore([f for d in docs for f in files_by_doc[d]])
            state = ipb_state(files_by_doc["IPB"], store)
            base = base or state
            term_rows, term_out = terms(Router(store, Options()), docs, golds)
            q_rows, q_out = questions(store, files_by_doc, sets, docs)
            with open(OUT / f"r{r}-S{k}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in [*term_rows, *q_rows])
            metrics["runs"].setdefault(f"r{r}", {})[f"S{k}"] = {
                "docs": docs, "files": len(store.files), "keys": store.key_count,
                "integrity": {key: {"size": len(base[key]), "changed": changed(base[key], state[key])} for key in base},
                "terms": term_out, "questions": q_out}
            print(f"r{r} S{k} {docs}: keys {store.key_count}  IPB pointers changed "
                  f"{metrics['runs'][f'r{r}'][f'S{k}']['integrity']['pointers']['changed']}", file=sys.stderr)
        stages = metrics["runs"][f"r{r}"]
        for k in ("S2", "S3"):
            for name in ("ours", "ipb"):
                now, s1, s2 = (stages[s]["questions"][name]["IPB"] for s in (k, "S1", "S2"))
                stages[k].setdefault("interference", {})[name] = {
                    c: round(now[f"{c}.top1"] - (s2 if c in IDF else s1)[f"{c}.top1"], 4) for c in CONDITIONS}
    bad = check_convergence(metrics)
    metrics["converges_to_r6_pool"] = not bad
    (HERE / "r5_metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    assert not bad, "S3 differs from the 6th-round pool numbers:\n" + "\n".join(bad[:20])
    lines = []
    for r, st in metrics["runs"].items():
        for k, s in st.items():
            ipb = s["questions"]["ours"]["IPB"]
            new = s["docs"][-1]
            lines.append(f"{r} {k}: IPB 포인터 변화 {s['integrity']['pointers']['changed']:.0%}, "
                         f"{new} 용어(용어집) {s['terms'][new]['glossary_term']['exact_own']}, "
                         f"IPB CQ top1 lexical4 {ipb['lexical4.top1']} / lexical4_idf {ipb['lexical4_idf.top1']}")
    print("\n".join(lines), file=sys.stderr)


if __name__ == "__main__":
    assert changed({1, 2}, {1, 2}) == 0.0 and changed({1, 2}, {1, 3}) == 1.0
    main()

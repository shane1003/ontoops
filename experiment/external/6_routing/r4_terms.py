"""외부-6 R4: term-level routing. Does a term the manual itself uses route to that manual's graph?

    R=../ontorouter
    uv run --project $R python r4_terms.py

No model is called. Terms: the gold of 외부-3 (external/3_term_coverage/term_coverage.gold) for IPB,
ADRP and ADP: glossary terms, abbreviations (short or long form) and index headwords (with the
variants 외부-3 allows: parentheticals dropped, acronym in parentheses, inverted "X, Y",
cross-reference targets). A leading "*" (the glossary's mark for a term this manual defines) is
stripped before lookup: it is not part of the term, and 외부-3 dropped it with the rest of the
punctuation. Publication codes and staff designations (FM 3-0, G-2) are left out of
the main numbers, as in 외부-3, and counted in `with_codes`.

For each run number r a store holds the five r graphs (as in R1). Every variant of an item is
looked up; an item takes the union of what its variants return.

  strict   exact tier without folding (r1_routing.StrictRouter)
  fold     exact tier with plural folding and dropped parentheticals (the default)

Per item: exact_own (its manual's graph is among the results), exact_only_own (it is the only
graph in the results), with_lexical (its graph is in the results or the lexical top 5).
fold.overlap splits the items by which of the other two manuals' graphs come back beside their own
under folding (only, with_<manual>, all_others, missing); sen and equi graphs are ignored there.

Output: runs/external/6_routing/r4/r<r>.jsonl and external/6_routing/r4_metrics.json.

--index, --tag as in r1_routing. --pool domain: the store holds only the defense pool (IPB, ADRP, ADP),
so sen and equi graphs can no longer appear in results (exact_only_own, with_lexical change).
"""

import argparse

import json
import sys
from collections import defaultdict
from pathlib import Path

from ontorouter.routing import Options, Router
from ontorouter.store import TtlStore

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "3_term_coverage"))
from r1_routing import POOLS, StrictRouter, add_args, outputs, router_version, run_dirs, snapshot_files  # noqa: E402
from term_coverage import gold  # noqa: E402

MANUALS = ["IPB", "ADRP", "ADP"]
CATEGORIES = ["glossary_term", "abbreviation", "index"]
CONDITIONS = ("strict", "fold")


def doc_of(graph_id: str) -> str:
    return graph_id.split("/")[0]


def route(router: Router, variants: list[str]) -> tuple[set[str], set[str]]:
    exact, lexical = set(), set()
    for v in (v.lstrip("*").strip() for v in variants):
        if not v:
            continue
        out = router.lookup(v, Options(k=5, tiers="lexical"))
        exact |= {doc_of(e.graph_id) for e in out.results}
        lexical |= {doc_of(e.graph_id) for e in out.lexical}
    return exact, lexical


def rate(rows: list[dict], key: str) -> float | None:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None


def overlap(row: dict) -> str:
    """Which other manuals' graphs come back beside this manual's, under folding."""
    got = set(row["fold"]["exact"]) & set(MANUALS)
    if row["manual"] not in got:
        return "missing"
    others = sorted(got - {row["manual"]})
    return "only" if not others else ("all_others" if len(others) == len(MANUALS) - 1 else f"with_{others[0]}")


def summarize(rows: list[dict]) -> dict:
    out = {"items": len(rows)}
    kinds = ["only", *(f"with_{m}" for m in MANUALS), "all_others", "missing"]
    out["fold.overlap"] = {k: rate([{"x": overlap(r) == k} for r in rows], "x") for k in kinds}
    for c in CONDITIONS:
        for m in ("exact_own", "exact_only_own", "with_lexical"):
            out[f"{c}.{m}"] = rate([r[c] for r in rows], m)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    add_args(p)
    a = p.parse_args()
    docs = next(pool for pool in POOLS[a.pool] if set(MANUALS) <= set(pool))
    dirs = run_dirs(a.index)
    out_dir, metrics_file = outputs("r4", a.tag)
    golds = {m: gold(m) for m in MANUALS}
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"router": router_version(), "index": str(a.index), "pool": a.pool, "store_docs": docs, "runs": {}}
    for r in range(3):
        store = TtlStore([f for d in docs for f in snapshot_files(dirs[(d, r)])])
        routers = {"strict": StrictRouter(store, Options()), "fold": Router(store, Options())}
        rows = []
        for manual in MANUALS:
            for cat in CATEGORIES:
                for item in golds[manual][cat]:
                    row = {"manual": manual, "category": cat, "item": item["item"], "code": item["code"]}
                    for c in CONDITIONS:
                        exact, lexical = route(routers[c], item["variants"])
                        row[c] = {"exact": sorted(exact), "lexical": sorted(lexical - exact),
                                  "exact_own": manual in exact, "exact_only_own": exact == {manual},
                                  "with_lexical": manual in exact | lexical}
                    rows.append(row)
        with open(out_dir / f"r{r}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        groups: dict[str, dict] = defaultdict(dict)
        for manual in MANUALS:
            for cat in CATEGORIES:
                sel = [x for x in rows if x["manual"] == manual and x["category"] == cat]
                groups[manual][cat] = summarize([x for x in sel if not x["code"]])
                groups[manual][cat]["with_codes"] = summarize(sel)
        metrics["runs"][f"r{r}"] = groups
        if r == 0:
            # One real term per (manual, overlap kind), for the results page to show what a row means.
            metrics["examples"] = {
                m: {k: next((x["item"].lstrip("*") for c in CATEGORIES for x in sorted(rows, key=lambda x: x["item"].lstrip("*").lower())
                             if x["manual"] == m and x["category"] == c and not x["code"] and overlap(x) == k), None)
                    for k in ["only", *(f"with_{o}" for o in MANUALS), "all_others", "missing"]}
                for m in MANUALS}
        ipb = groups["IPB"]["glossary_term"]
        print(f"r{r}: IPB glossary {ipb['items']}  strict {ipb['strict.exact_own']}  fold {ipb['fold.exact_own']}  "
              f"+lexical {ipb['fold.with_lexical']}  only-IPB {ipb['fold.exact_only_own']}", file=sys.stderr)
    metrics_file.write_text(json.dumps(metrics, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""외부-6 R2: typo and out-of-vocabulary robustness of the lexical channel, over a threshold sweep.

    R=../ontorouter
    uv run --project $R python r2_robustness.py           # needs oov.tsv reviewed (keep = y/n)
    uv run --project $R python r2_robustness.py --draft   # every oov.tsv row, result marked draft

No model is called. Lookups use the strict exact tier (r1_routing.StrictRouter).
The store holds the five r0 graphs (TBox + ABox).

Typos: up to 100 normalized labels per document, seed 20261130, excluding one-word labels of three
characters or fewer. A document's pool is every label it holds, shared or not; pools are drawn
smallest first and a label is drawn once. sen and equi hold fewer than 100, so all of theirs are used. Label i gets type i % 5: deletion, substitution, insertion, adjacent
transposition, or two of those. Edits touch letters only. A typo that is itself a label of the store
is counted as a collision and left out of recall. Hit: one of the label's own (graph, IRI) pointers
is in the lexical top 5.

OOV: hand-written out-of-domain terms (oov.tsv, written before looking at the index). exact_rate:
share with any result. suggest_rate: share with at least one lexical suggestion (false suggestion).

Thresholds: LEXICAL_MIN_SCORE from 0.60 to 0.95 in steps of 0.05.

Output: runs/external/6_routing/r2/{typo,oov}.jsonl and external/6_routing/r2_metrics.json.

--index, --tag as in r1_routing. --pool domain: the typo set is still drawn from the five-graph store
(the same rows as --pool all for that index), but each typo is looked up only in its document's
domain pool, its targets are the pointers inside that pool, and a collision is a typo that is a label
of that pool. Each OOV term is looked up in every pool: exact / suggests are true when any pool
returns something, and the sweep adds the per-pool rates (oov_suggest_rate.<first doc of pool>).
"""

import argparse
import csv
import json
import random
import string
import sys
from collections import defaultdict
from pathlib import Path

from ontorouter.routing import Options
from ontorouter.store import TtlStore

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r1_routing import DOCS, POOLS, StrictRouter, add_args, outputs, router_version, run_dirs, snapshot_files, store_keys  # noqa: E402

SEED = 20261130
PER_DOC = 100
THRESHOLDS = [round(0.60 + 0.05 * i, 2) for i in range(8)]
TYPES = ["deletion", "substitution", "insertion", "transposition", "two_edits"]


def letters(s: str) -> list[int]:
    return [i for i, ch in enumerate(s) if ch.isalpha()]


def edit(s: str, kind: str, rng: random.Random) -> str:
    pos = letters(s)
    i = rng.choice(pos)
    if kind == "deletion":
        return s[:i] + s[i + 1:]
    if kind == "substitution":
        return s[:i] + rng.choice([c for c in string.ascii_lowercase if c != s[i]]) + s[i + 1:]
    if kind == "insertion":
        return s[:i] + rng.choice(string.ascii_lowercase) + s[i:]
    pairs = [j for j in pos if j + 1 < len(s) and s[j + 1].isalpha() and s[j] != s[j + 1]]
    if not pairs:  # no transposable pair: fall back to a substitution
        return edit(s, "substitution", rng)
    j = rng.choice(pairs)
    return s[:j] + s[j + 1] + s[j] + s[j + 2:]


def make_typo(label: str, kind: str, rng: random.Random) -> str:
    if kind != "two_edits":
        return edit(label, kind, rng)
    first, second = rng.sample(TYPES[:4], 2)
    return edit(edit(label, first, rng), second, rng)


def typo_set(store: TtlStore) -> list[dict]:
    pools: dict[str, set[str]] = defaultdict(set)
    for key in store_keys(store):
        if " " not in key and len(key) <= 3:
            continue
        for row in store.exact(key):
            pools[row.graph_id.split("/")[0]].add(key)
    rng = random.Random(SEED)
    rows, taken = [], set()
    # Smallest pool first, so a label shared with a large document stays available to the small one.
    for doc in sorted(DOCS, key=lambda d: len(pools[d])):
        pool = sorted(pools[doc] - taken)
        for i, label in enumerate(rng.sample(pool, min(PER_DOC, len(pool)))):
            taken.add(label)
            kind = TYPES[i % len(TYPES)]
            typo = make_typo(label, kind, rng)
            rows.append({"doc": doc, "label": label, "type": kind, "typo": typo,
                         "targets": sorted({(r.graph_id, r.iri) for r in store.exact(label)})})
    return rows


def load_oov(draft: bool) -> list[dict]:
    with open(HERE / "oov.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    unreviewed = [r["term"] for r in rows if r["keep"].strip().lower() not in ("y", "n")]
    if unreviewed and not draft:
        sys.exit(f"oov.tsv: {len(unreviewed)} rows without keep=y/n; review them or pass --draft")
    for r in rows:
        r["kept"] = draft or r["keep"].strip().lower() == "y"
    return rows


def rate(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--draft", action="store_true", help="use unreviewed oov.tsv rows")
    add_args(p)
    a = p.parse_args()
    dirs = run_dirs(a.index)
    out_dir, metrics_file = outputs("r2", a.tag)
    store = TtlStore([f for doc in DOCS for f in snapshot_files(dirs[(doc, 0)])])
    typos, oov = typo_set(store), load_oov(a.draft)
    pools = {pool[0]: pool for pool in POOLS[a.pool]}  # named by first doc
    routers = {}
    for name, pool in pools.items():
        s = store if a.pool == "all" else TtlStore([f for doc in pool for f in snapshot_files(dirs[(doc, 0)])])
        routers[name] = (s, StrictRouter(s, Options()))
    pool_of = {doc: name for name, pool in pools.items() for doc in pool}
    for row in typos:
        s, _ = routers[pool_of[row["doc"]]]
        row["targets"] = [x for x in row["targets"] if x[0].split("/")[0] in pools[pool_of[row["doc"]]]]
        row["collision"] = bool(s.exact(row["typo"]))
        row["hit"] = {}
    for row in oov:
        row["exact_by_pool"] = {n: bool(r.lookup(row["term"], Options(tiers="exact")).results)
                                for n, (_, r) in routers.items()}
        row["exact"] = any(row["exact_by_pool"].values())
        row["suggests"], row["suggests_by_pool"] = {}, {}
    for t in THRESHOLDS:
        opts = Options(k=5, tiers="lexical", min_score=t)
        for row in typos:
            out = routers[pool_of[row["doc"]]][1].lookup(row["typo"], opts)
            targets = {tuple(x) for x in row["targets"]}
            row["hit"][str(t)] = any((e.graph_id, e.iri) in targets for e in out.lexical)
        for row in oov:
            by = {n: bool(r.lookup(row["term"], opts).lexical) for n, (_, r) in routers.items()}
            row["suggests_by_pool"][str(t)] = by
            row["suggests"][str(t)] = any(by.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("typo", typos), ("oov", oov)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    usable = [r for r in typos if not r["collision"]]
    sweep = []
    for t in THRESHOLDS:
        k = str(t)
        sweep.append({
            "threshold": t,
            "typo_recall5": rate([r["hit"][k] for r in usable]),
            **{f"typo_recall5.{kind}": rate([r["hit"][k] for r in usable if r["type"] == kind]) for kind in TYPES},
            **{f"typo_recall5.{doc}": rate([r["hit"][k] for r in usable if r["doc"] == doc]) for doc in DOCS},
            "oov_suggest_rate": rate([r["suggests"][k] for r in oov if r["kept"]]),
            # every written row, the excluded ones too: the review was not blind
            "oov_suggest_rate_all_rows": rate([r["suggests"][k] for r in oov]),
            **({f"oov_suggest_rate.{n}": rate([r["suggests_by_pool"][k][n] for r in oov if r["kept"]])
                for n in pools} if len(pools) > 1 else {}),
        })
    metrics = {"router": router_version(), "index": str(a.index), "pool": a.pool, "draft_oov": a.draft, "typos": len(typos),
               "collisions": len(typos) - len(usable), "oov_terms": sum(r["kept"] for r in oov),
               "oov_rows": len(oov), "oov_excluded": [r["term"] for r in oov if not r["kept"]],
               "typos_by_doc": {d: sum(r["doc"] == d for r in typos) for d in DOCS},
               "oov_exact_rate": rate([r["exact"] for r in oov]), "sweep": sweep}
    if len(pools) > 1:
        metrics["oov_exact_rate_by_pool"] = {n: rate([r["exact_by_pool"][n] for r in oov]) for n in pools}
    metrics_file.write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    for s in sweep:
        print(f"t={s['threshold']:.2f}  typo recall@5 {s['typo_recall5']}  oov suggest {s['oov_suggest_rate']}",
              file=sys.stderr)
    print(f"typos {len(typos)} (collisions {metrics['collisions']}), oov {len(oov)} "
          f"(exact {metrics['oov_exact_rate']}){' DRAFT' if a.draft else ''}", file=sys.stderr)


if __name__ == "__main__":
    main()

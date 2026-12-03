"""절제-1 6차 analysis for the paper: T_c (6차 r0, full 합의) vs T_r (합의 cut down to select_triples), sen and equi.

Per document, question set (CQ_r, CQ_c, gold) and run (eval_mt = multiturn main run, eval = single-turn check):
answered rate and mean loop score (gpt-oss loop judge, failed = 0) on both graphs, and the paired comparison over the
same questions: discordant pairs with an exact McNemar p (answered), and the mean score difference T_r - T_c with a
paired bootstrap 95% CI. Gold is tested over the distinct questions (cqs/gold_<slug>_dedup.jsonl asked each once),
so duplicated gold rows do not count twice. Also the size of both graphs and what 합의 kept.

    python3 ablation/1_cq_triple/analyze_r6.py   # runs/ablation/1_cq_triple_r6/analysis.json
"""
import json
import random
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "runs" / "ablation" / "1_cq_triple_r6"
BUILDS = {"sen": {"T_c": ROOT / "runs/bb9ac645-5cc6-4112-a64f-325b5a0c973f", "T_r": D / "4e1922aa-1681-40fa-b565-ef46773f3b68"},
          "equi": {"T_c": ROOT / "runs/9fd9a499-f280-41f2-ae02-11f903bca056", "T_r": D / "06b60417-ed7f-4397-a71f-2aede92ce21e"}}
VARIANT = {"T_c": "r0", "T_r": "tr-cqr"}
# Gold split (external/5_queryability/gold_origin.jsonl): origin = where the CQ comes from in the document (doc: question
# and answer both in it; no_term: a term the gold coined; no_concept: not in it), string_group = the answer string in
# the document (no_answer) and copied from the gold prompt's few-shot examples (fewshot) or not (other).
ORIGIN = {(o["document"], f'{o["question"]}\t{o["answer"]}'): o
          for o in map(json.loads, (ROOT / "external/5_queryability/gold_origin.jsonl").read_text(encoding="utf-8").splitlines())}
GOLD_SPLIT = {"gold:doc": ("origin", "doc"), "gold:no_term": ("origin", "no_term"), "gold:no_concept": ("origin", "no_concept"),
              "gold:no_answer": ("string_group", "no_answer"), "gold:fewshot": ("string_group", "in_doc_fewshot"),
              "gold:other": ("string_group", "in_doc_other")}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p over the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(diffs: list[float], reps: int = 10000, seed: int = 0) -> list[float]:
    rnd, n = random.Random(seed), len(diffs)
    means = sorted(sum(rnd.choices(diffs, k=n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 3), round(means[int(0.975 * reps)], 3)]


def compare(tc: dict, tr: dict) -> dict:
    keys = sorted(tc.keys() & tr.keys())
    a = {k: tc[k]["end"] == "judged" for k in keys}
    b = {k: tr[k]["end"] == "judged" for k in keys}
    only_r, only_c = sum(b[k] and not a[k] for k in keys), sum(a[k] and not b[k] for k in keys)
    diffs = [tr[k]["score"] - tc[k]["score"] for k in keys]
    return {"n": len(keys),
            "answered_T_c": sum(a.values()), "answered_T_r": sum(b.values()),
            "both": sum(a[k] and b[k] for k in keys), "neither": sum(not a[k] and not b[k] for k in keys),
            "only_T_r": only_r, "only_T_c": only_c, "mcnemar_p": round(mcnemar(only_r, only_c), 3),
            "score_T_c": round(sum(tc[k]["score"] for k in keys) / len(keys), 3),
            "score_T_r": round(sum(tr[k]["score"] for k in keys) / len(keys), 3),
            "score_diff": round(sum(diffs) / len(diffs), 3), "score_diff_ci95": boot_ci(diffs),
            "rounds_T_c": round(sum(tc[k]["cycles"] for k in keys if a[k]) / max(1, sum(a.values())), 2),
            "rounds_T_r": round(sum(tr[k]["cycles"] for k in keys if b[k]) / max(1, sum(b.values())), 2)}


def records(run: str, prefix: str, slug: str, graph: str) -> dict:
    """Keyed by (question, answer) for gold: the single-turn run asked every gold row, duplicates included."""
    recs = jsonl(D / run / f"{prefix}-{slug}-{VARIANT[graph]}__ontoops.jsonl")
    if prefix == "gold":
        return {f'{r["question"]}\t{r["answer"]}': r for r in reversed(recs)}  # first record of a duplicate wins
    return {r["key"]: r for r in recs}


def build_stats(path: Path) -> dict:
    sel = jsonl(path / "concept_selection.jsonl")
    src = [s for s in sel if s["round"] == "source"]
    supported = {t for s in src if s["correct"] for t in set(s["chosen_ids"]) & set(s["used_ids"] or [])}
    return {"cq_product": len(jsonl(path / "cq_product.jsonl")), "triple_product": len(jsonl(path / "triple_product.jsonl")),
            "source_round_cqs": len(src), "source_round_correct": sum(s["correct"] for s in src),
            "supported_triples": len(supported), "concept_triples": len(jsonl(path / "concept_triple.jsonl")),
            "entities": len(jsonl(path / "onto_entity.jsonl")), "properties": len(jsonl(path / "onto_property.jsonl")),
            "edges": len(jsonl(path / "onto_edge.jsonl"))}


def main() -> None:
    out = {"graphs": {slug: {g: build_stats(p) for g, p in b.items()} for slug, b in BUILDS.items()}, "runs": {}}
    for run in ("eval_mt", "eval"):
        res = {}
        pooled = {s: ([], []) for s in ("CQ_r", "CQ_c", "gold", *GOLD_SPLIT)}
        for slug in ("sen", "equi"):
            sets = {r["key"]: r["sets"] for r in jsonl(D / "cqs" / f"{slug}.jsonl")}
            ours = {g: records(run, "ourcq", slug, g) for g in VARIANT}
            gold = {g: records(run, "gold", slug, g) for g in VARIANT}
            groups = {"CQ_r": {g: {k: r for k, r in ours[g].items() if "cqp" in sets.get(k, [])} for g in VARIANT},
                      "CQ_c": {g: {k: r for k, r in ours[g].items() if "cqc" in sets.get(k, [])} for g in VARIANT},
                      "gold": gold}
            for name, (field, value) in GOLD_SPLIT.items():
                groups[name] = {g: {k: r for k, r in gold[g].items() if ORIGIN[(slug, k)][field] == value} for g in VARIANT}
            res[slug] = {s: compare(v["T_c"], v["T_r"]) for s, v in groups.items()}
            for s, v in groups.items():  # pooled: keys made unique per document
                pooled[s][0].append({f"{slug}:{k}": r for k, r in v["T_c"].items()})
                pooled[s][1].append({f"{slug}:{k}": r for k, r in v["T_r"].items()})
        res["pooled"] = {s: compare({k: r for d in c for k, r in d.items()}, {k: r for d in t for k, r in d.items()})
                         for s, (c, t) in pooled.items()}
        out["runs"][run] = res
    (D / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for run, res in out["runs"].items():
        print(f"\n== {run}")
        for slug, row in res.items():
            for s, c in row.items():
                print(f"{slug:6} {s:15} n={c['n']:3} ans T_c {c['answered_T_c']:3} T_r {c['answered_T_r']:3} "
                      f"only_r {c['only_T_r']:2} only_c {c['only_T_c']:2} p={c['mcnemar_p']:.3f}  "
                      f"score {c['score_T_c']:.3f} vs {c['score_T_r']:.3f} diff {c['score_diff']:+.3f} {c['score_diff_ci95']}  "
                      f"rounds {c['rounds_T_c']} / {c['rounds_T_r']}")
    print(json.dumps(out["graphs"], indent=1))


if __name__ == "__main__":
    assert abs(mcnemar(0, 6) - 0.03125) < 1e-9 and mcnemar(3, 3) == 1.0
    main()

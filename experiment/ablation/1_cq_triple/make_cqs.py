"""CQ files for 절제-1 (sen, equi; CQ_r, CQ_c, gold vs T_r, T_c): per document, CQ_r (r0
cq_product), each record flagged cqp, and cqc when it is in CQ_c (judged correct in r0's source round of
concept-support). Keys are r0's cq ids, so the same CQ has the same key on every ontology. No model call.

    python3 ablation/1_cq_triple/make_cqs.py   # runs/ablation/1_cq_triple/cqs/<slug>.jsonl
    python3 ablation/1_cq_triple/make_cqs.py --out runs/ablation/1_cq_triple_r6/cqs   # 6차
"""
import argparse
import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
OUT = EXP / "runs" / "ablation" / "1_cq_triple" / "cqs"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--index", type=Path, default=EXP / "runs" / "index.tsv", help="the runs index r0 is taken from")
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(a.index, encoding="utf-8") as f:
        src = {r["slug"]: r["document_id"] for r in csv.DictReader(f, delimiter="\t") if r["run"] == "0" and r["status"] == "done"}
    for slug in ("sen", "equi"):
        d = EXP / "runs" / src[slug]
        load = lambda t: [json.loads(x) for x in (d / f"{t}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
        recs = {r["cq_id"]: {"key": r["cq_id"], "document": slug, "page": r["paragraph_id"], "index": r["cq_id"],
                             "question": r["question"], "answer": r["answer"], "sets": ["cqp"]} for r in load("cq_product")}
        for r in load("concept_selection"):
            if r["round"] == "source" and r["correct"]:
                recs[r["cq_id"]]["sets"].append("cqc")
        with open(out / f"{slug}.jsonl", "w", encoding="utf-8") as f:
            for rec in recs.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{slug}: CQ_r {len(recs)}  CQ_c {sum('cqc' in r['sets'] for r in recs.values())}")


if __name__ == "__main__":
    main()

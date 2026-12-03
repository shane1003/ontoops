"""절제-1 summary: how many CQs of each question set the loop answered on T_c and T_r.

Ontologies: T_c = r0 (built with full 합의), T_r = tr-cqr (T_r + CQ_r with 합의 cut down to select_triples).
Question sets: CQ_r (cqs/<slug>.jsonl), CQ_c (its records flagged cqc: r0's CQ_c, the same CQs on both
ontologies) and gold. Answered = end judged (the gpt-oss loop judge gave a round a score > 0 within 10 rounds);
rounds = the mean round of the answered CQs. Claude's scores come later.

    python3 ablation/1_cq_triple/summarize.py   # runs/ablation/1_cq_triple/summary.json
    python3 ablation/1_cq_triple/summarize.py --dir runs/ablation/1_cq_triple_r6 --names r6 --rounds 7   # 6차

Per cell also: by_round = answered CQs per round (1..rounds) and failed = end max_rounds; score = mean loop
score over all CQs (failed = 0), score_answered = over the answered; calls / explored = mean tool calls per CQ (every
call incl. submit_query / exploration calls only); per target, seconds = the wall time of its runs in eval/run.log.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

A = Path(__file__).resolve().parents[2] / "runs" / "ablation" / "1_cq_triple"
ONTOLOGIES = {"tr-cqr": "T_r (합의 없음)", "r0": "T_c (r0)"}
SETS = {"CQ_r": "cqp", "CQ_c": "cqc"}


def records(path: Path) -> dict:
    """Records by CQ key. A record asked once for several identical gold rows (dup_keys, cqs/gold_<slug>_dedup.jsonl)
    stands for each of them, so a cell still counts every gold row."""
    out = {}
    for r in map(json.loads, path.read_text(encoding="utf-8").splitlines() if path.exists() else []):
        out.update({k: r for k in r.get("dup_keys") or [r["key"]]})
    return out


def mean(xs: list) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def cell(recs: list[dict], rounds: int = 10) -> dict:
    answered = [r for r in recs if r["end"] == "judged"]
    return {"n": len(recs), "answered": len(answered), "rate": round(len(answered) / len(recs), 3) if recs else None,
            "rounds": round(sum(r["cycles"] for r in answered) / len(answered), 2) if answered else None,
            "by_round": {str(i): sum(r["cycles"] == i for r in answered) for i in range(1, rounds + 1)},
            "failed": sum(r["end"] == "max_rounds" for r in recs),
            "score": mean([r["score"] for r in recs]), "score_answered": mean([r["score"] for r in answered]),
            "calls": mean([len(r["calls"]) for r in recs]), "explored": mean([r["explored"] for r in recs])}


def seconds(run_log: Path) -> dict:
    """Wall seconds per target: sum over its start .. end pairs in run.log (a rerun adds a pair)."""
    out, open_ = {}, {}
    for m in re.finditer(r"^(\S+) (start|end) (\S+)", run_log.read_text(encoding="utf-8") if run_log.exists() else "", re.M):
        at, what, name = datetime.fromisoformat(m[1]), m[2], m[3]
        if what == "start":
            open_[name] = at
        elif name in open_:
            out[name] = out.get(name, 0) + int((at - open_.pop(name)).total_seconds())
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=A, help="holds cqs/ and eval/; summary.json is written here")
    p.add_argument("--names", default="", choices=["", "r6"], help="r6: targets named as in explore_run_r6.sh")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--eval", default="eval", help="subdirectory of --dir with the records (eval_mt: the multiturn run)")
    a = p.parse_args(argv)
    d, out = a.dir, {}
    secs = seconds(d / a.eval / "run.log")
    target = (lambda slug, v, s: f"{'ourcq' if s == 'cqr' else 'gold'}-{slug}-{v}__ontoops") if a.names == "r6" \
        else (lambda slug, v, s: f"{slug}-{v}__{s}")
    for slug in ("sen", "equi"):
        cq_file = d / "cqs" / f"{slug}.jsonl"
        sets = {r["key"]: r["sets"] for r in map(json.loads, cq_file.read_text(encoding="utf-8").splitlines())}
        table = {}
        for v, name in ONTOLOGIES.items():
            ours = records(d / a.eval / f"{target(slug, v, 'cqr')}.jsonl")
            gold = records(d / a.eval / f"{target(slug, v, 'gold')}.jsonl")
            if not ours and not gold:
                continue
            row = {s: cell([r for k, r in ours.items() if flag in sets[k]], a.rounds) for s, flag in SETS.items()}
            row["gold"] = cell(list(gold.values()), a.rounds)
            row["seconds"] = {s: secs.get(target(slug, v, s)) for s in ("cqr", "gold")}
            row["targets"] = {s: target(slug, v, s) for s in ("cqr", "gold")}
            table[name] = row
        out[slug] = table
    (d / ("summary.json" if a.eval == "eval" else f"summary_{a.eval}.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for slug, table in out.items():
        print(f"\n{slug}\t" + "\t".join([*SETS, "gold"]))
        for name, row in table.items():
            print(name, *(f"{row[s]['answered']}/{row[s]['n']} ({row[s]['rate']})" for s in [*SETS, "gold"]), sep="\t")


if __name__ == "__main__":
    main()

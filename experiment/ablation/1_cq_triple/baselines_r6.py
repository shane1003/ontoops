"""외부-7 6차, 베이스라인 비교: the gold CQs of sen/equi on T_c (6차 r0) and on the four released baseline ontologies of
towards_automated_ontology_generation (records of external/5_queryability/explore_run_r6_baselines.sh), both asked with
the multiturn loop. Same pairing, counts and tests as analyze_r6.py; "baseline" takes the place of its T_r.

    python3 ablation/1_cq_triple/baselines_r6.py   # runs/external/5_queryability/r6/baselines_mt/summary.json
"""
import json

from analyze_r6 import GOLD_SPLIT, ORIGIN, ROOT, compare, jsonl, records

B = ROOT / "runs" / "external" / "5_queryability" / "r6" / "baselines_mt"
BASELINES = {"sen": ["base_sen", "multi_sen"], "equi": ["copy", "multi_qa_2"]}


def main() -> None:
    out = {}
    for slug, names in BASELINES.items():
        tc = records("eval_mt", "gold", slug, "T_c")
        for name in names:
            base = {f'{r["question"]}\t{r["answer"]}': r for r in jsonl(B / f"gold-{slug}__{name}.jsonl")}
            assert base.keys() == tc.keys(), (slug, name, len(base), len(tc))
            groups = {"gold": tc.keys(), **{g: {k for k in tc if ORIGIN[(slug, k)][f] == v} for g, (f, v) in GOLD_SPLIT.items()}}
            out[f"{slug}:{name}"] = {
                g: {k.replace("T_r", "baseline"): v
                    for k, v in compare({k: tc[k] for k in ks}, {k: base[k] for k in ks}).items()} if ks else {"n": 0}
                for g, ks in groups.items()}
    (B / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for target, res in out.items():
        print(f"\n== {target}")
        for g, c in res.items():
            if c["n"]:
                print(f'{g:16} n={c["n"]:3}  T_c {c["answered_T_c"]:3}  baseline {c["answered_baseline"]:3}  '
                      f'only {c["only_baseline"]}/{c["only_T_c"]}  p={c["mcnemar_p"]}  '
                      f'score {c["score_T_c"]} -> {c["score_baseline"]} {c["score_diff_ci95"]}  rounds {c["rounds_T_c"]} / {c["rounds_baseline"]}')


if __name__ == "__main__":
    main()

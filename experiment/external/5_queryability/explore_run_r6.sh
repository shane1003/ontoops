#!/usr/bin/env bash
# 6차(develop 1482407) 내부 CQ·외부 Gold Set 답변 가능 여부, 탐색형(외부-5b, explore_loop.py)만.
# 19 question sets x ontology:
#   ourcq-<doc>-r<run>__ontoops  our cq_product of the run on its own ontology (sen, equi: all; IPB: --sample 200 --seed 0,
#                                simple random, no per-paragraph strata)                                  9
#   gold-<doc>-r<run>__ontoops   gold CQs of sen/equi on the run's ontology                                 6
#   gold-<doc>__<baseline>       gold CQs on the baselines (sen: base_sen, multi_sen; equi: copy, multi_qa_2) 4
# IPB external CQs (98) are left out. Up to 7 rounds per CQ (10 in 절제-1).
# Settings as 절제-1 (ablation/1_cq_triple/run_eval.sh): gpt-oss-120b (GPUs 0-1) explores, writes and judges, reasoning_effort
# high, max_tokens 32768, --label-predicates, up to 10 rounds per CQ, leak-off. Claude re-judges afterwards.
# PROCS processes (default 8, largest sets first) x WORKERS requests (default 8): at most 64 at once on the one server.
# Run from experiment/: setsid nohup bash external/5_queryability/explore_run_r6.sh >> runs/external/5_queryability/r6/explore/run.log 2>&1 &
# Smoke: LIMIT=5 OUT=runs/external/5_queryability/r6/smoke. A rerun skips the CQs that already have a record.
set -u
cd "$(dirname "$0")/../.."  # experiment/
R=runs/external/5_queryability/r6
OUT=${OUT:-$R/explore}
B=baselines/towards_automated_ontology_generation/ontology
mkdir -p "$OUT" "$R/cqs"

# CQ files (the fields of cross_prep.py write_cqs), written once
python3 - "$R/cqs" <<'EOF'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
for x in csv.DictReader(open("runs/index.tsv", encoding="utf-8"), delimiter="\t"):
    f = out / f"{x['slug']}-r{x['run']}.jsonl"
    if x["slug"] not in ("sen", "equi", "IPB") or x["status"] != "done" or f.exists():
        continue
    rows = [json.loads(l) for l in open(f"runs/{x['document_id']}/cq_product.jsonl", encoding="utf-8") if l.strip()]
    f.write_text("".join(json.dumps({"key": r["cq_id"], "document": x["slug"], "page": r["paragraph_id"], "index": r["cq_id"],
                                     "question": r["question"], "answer": r["answer"]}, ensure_ascii=False) + "\n" for r in rows),
                 encoding="utf-8")
EOF

# one job per line: name|document|--run or --single|source|extra args
jobs() {
  for run in 0 1 2; do
    d=$(awk -F'\t' -v r=$run '$1=="IPB" && $2==r && $4=="done" {print $3}' runs/index.tsv)
    echo "ourcq-IPB-r${run}__ontoops|IPB|--run|$d|--cqs $R/cqs/IPB-r$run.jsonl --sample 200 --seed 0"
  done
  for doc in sen equi; do
    for run in 0 1 2; do
      d=$(awk -F'\t' -v s=$doc -v r=$run '$1==s && $2==r && $4=="done" {print $3}' runs/index.tsv)
      echo "ourcq-$doc-r${run}__ontoops|$doc|--run|$d|--cqs $R/cqs/$doc-r$run.jsonl"
      echo "gold-$doc-r${run}__ontoops|$doc|--run|$d|"
    done
  done
  for t in sen:base_sen sen:multi_sen equi:copy equi:multi_qa_2; do
    echo "gold-${t%%:*}__${t#*:}|${t%%:*}|--single|$B/${t#*:}.ttl|"
  done
}

one() {
  IFS='|' read -r name doc mode src extra <<< "$1"
  echo "$(date -Iseconds) start $name"
  # shellcheck disable=SC2086
  LLM_BASE_URL=${LLM_BASE_URL:-http://llm-host:48778/v1} LLM_API_KEY=${LLM_API_KEY:-none} \
    uv run -q --python 3.12 --env-file .env --with openai --with rdflib --with langfuse \
    python external/5_queryability/explore_loop.py \
    --target "$name" --document "$doc" "$mode" "$src" $extra \
    --model gpt-oss-120b --reasoning-effort high --max-tokens 32768 --label-predicates --max-rounds 7 \
    --workers "${WORKERS:-8}" --limit "${LIMIT:-0}" --out-dir "$OUT" > "$OUT/$name.log" 2>&1
  echo "$(date -Iseconds) end $name exit $?"
}
export -f one
export R OUT B LIMIT WORKERS LLM_BASE_URL LLM_API_KEY 2>/dev/null
jobs | xargs -d '\n' -P "${PROCS:-8}" -I{} bash -c 'one "$1"' _ {}
echo "$(date -Iseconds) all done"

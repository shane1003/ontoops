#!/usr/bin/env bash
# 6차 베이스라인 비교: the deduplicated gold CQs of sen/equi on the four released baseline ontologies of
# towards_automated_ontology_generation (sen: base_sen, multi_sen; equi: copy, multi_qa_2), with the settings of the
# 절제-1 6차 multiturn run (run_eval.sh MULTITURN=1 GOLD_DEDUP=1 ROUNDS=7), so the records compare with its T_c ones
# (runs/ablation/1_cq_triple_r6/eval_mt/gold-<slug>-r0__ontoops.jsonl): gpt-oss-120b explores, writes and judges,
# reasoning_effort high, max_tokens 32768, --label-predicates, up to 7 rounds per CQ, leak-off.
# The baseline ontologies are not in this repository: clone them first, from experiment/:
#   git clone https://github.com/brains-group/towards_automated_ontology_generation baselines/towards_automated_ontology_generation
# Run from experiment/: setsid nohup bash external/5_queryability/explore_run_r6_baselines.sh >> runs/external/5_queryability/r6/baselines_mt/run.log 2>&1 &
# Smoke: LIMIT=2 OUT=runs/external/5_queryability/r6/baselines_mt_smoke. A rerun skips the CQs that already have a record.
set -u
cd "$(dirname "$0")/../.."  # experiment/
OUT=${OUT:-runs/external/5_queryability/r6/baselines_mt}
B=baselines/towards_automated_ontology_generation/ontology
C=runs/ablation/1_cq_triple_r6/cqs
mkdir -p "$OUT"
for t in sen:base_sen sen:multi_sen equi:copy equi:multi_qa_2; do
  slug=${t%%:*} base=${t#*:} name="gold-${t%%:*}__${t#*:}"
  ( echo "$(date -Iseconds) start $name"
    LLM_BASE_URL=${LLM_BASE_URL:-http://llm-host:48778/v1} LLM_API_KEY=${LLM_API_KEY:-none} \
      uv run -q --python 3.12 --env-file .env --with openai --with rdflib --with langfuse \
      python external/5_queryability/explore_loop.py \
      --target "$name" --document "$slug" --single "$B/$base.ttl" --cqs "$C/gold_${slug}_dedup.jsonl" \
      --model gpt-oss-120b --reasoning-effort high --max-tokens 32768 --label-predicates --max-rounds 7 --multiturn \
      --workers "${WORKERS:-8}" --limit "${LIMIT:-0}" --out-dir "$OUT" > "$OUT/$name.log" 2>&1
    echo "$(date -Iseconds) end $name exit $?" ) &
done
wait
echo "$(date -Iseconds) all done"

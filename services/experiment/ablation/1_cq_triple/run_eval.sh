#!/usr/bin/env bash
# 절제-1 (합의의 효과): T_c (r0, full 합의) vs T_r (tr-cqr of build_variants.py: T_r + CQ_r with
# 합의 cut down to select_triples), on sen and equi, x {CQ_r (cqs/<slug>.jsonl, flags cqp/cqc so CQ_c is a subset),
# gold CQ}, with the tool-exploring loop of 외부-5b (explore_loop.py: up to 10 rounds per CQ, leak-off). A CQ counts
# as answered when the loop judge gives a round a score > 0 (end = judged); after 10 failed rounds end = max_rounds.
# Claude re-judges the scores afterwards.
# gpt-oss-120b (GPUs 0-1) explores, writes the query and judges: reasoning_effort high, max_tokens 32768,
# --label-predicates.
# 8 processes (2 documents x 2 ontologies x 2 CQ sets, own graph and rdflib lock each) x WORKERS requests.
# Run from experiment/: setsid nohup bash ablation/1_cq_triple/run_eval.sh >> runs/ablation/1_cq_triple/eval/run.log 2>&1 &
# LIMIT=5 OUT=... for a smoke test. A rerun skips the CQs that already have a record.
# 6차: A=runs/ablation/1_cq_triple_r6 ROUNDS=7 NAMES=r6. NAMES=r6 names the targets as explore_run_r6.sh
# (ourcq-<slug>-<variant>__ontoops for CQ_r, gold-<slug>-<variant>__ontoops), so the T_c ones (variant r0) are its r0 targets.
# 6차 멀티턴: add MULTITURN=1 (explore_loop.py --multiturn) GOLD_DEDUP=1 (gold rows with the same
# question and answer asked once, cqs/gold_<slug>_dedup.jsonl; summarize.py copies the record to every row) OUT=$A/eval_mt.
set -u
cd "$(dirname "$0")/../.."  # experiment/
A=${A:-runs/ablation/1_cq_triple}
OUT=${OUT:-$A/eval}
mkdir -p "$OUT"
for slug in sen equi; do
  r0=$(awk -F'\t' -v s=$slug '$1==s && $2=="0" && $4=="done" {print $3}' runs/index.tsv)
  tr=$(awk -F'\t' -v s=$slug '$1==s && $2=="tr-cqr" && $5=="done" {print $4}' $A/index.tsv)
  for t in "r0|runs/$r0" "tr-cqr|$A/$tr"; do
    IFS='|' read -r variant dir <<< "$t"
    for set in cqr gold; do
      name="${slug}-${variant}__${set}"
      if [[ ${NAMES:-} == r6 ]]; then p=gold; [[ $set == cqr ]] && p=ourcq; name="$p-${slug}-${variant}__ontoops"; fi
      cqs=(); [[ $set == cqr ]] && cqs=(--cqs "$A/cqs/$slug.jsonl")
      [[ $set == gold && -n ${GOLD_DEDUP:-} ]] && cqs=(--cqs "$A/cqs/gold_${slug}_dedup.jsonl")
      mt=(); [[ -n ${MULTITURN:-} ]] && mt=(--multiturn)
      ( echo "$(date -Iseconds) start $name"
        LLM_BASE_URL=${LLM_BASE_URL:-http://llm-host:48778/v1} LLM_API_KEY=${LLM_API_KEY:-none} \
          uv run -q --python 3.12 --env-file .env --with openai --with rdflib --with langfuse \
          python external/5_queryability/explore_loop.py \
          --target "$name" --document "$slug" --run "$dir" "${cqs[@]}" \
          --model gpt-oss-120b --reasoning-effort high --max-tokens 32768 --label-predicates --max-rounds "${ROUNDS:-10}" "${mt[@]}" \
          --workers "${WORKERS:-8}" --limit "${LIMIT:-0}" --out-dir "$OUT" > "$OUT/$name.log" 2>&1
        echo "$(date -Iseconds) end $name exit $?" ) &
    done
  done
done
wait
echo "$(date -Iseconds) all done"

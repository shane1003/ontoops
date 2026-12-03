#!/usr/bin/env bash
# Logs local-model's vLLM load every 5 s while run_queue.py runs (runs/queue.pid exists).
# run_queue.py starts it; the failure report reads the stage's window from this file.
# Columns: time, running, waiting, preemptions (cumulative), KV use of the fullest engine.
out=runs/vllm_load.tsv
[ -s "$out" ] || printf 'time\trunning\twaiting\tpreemptions_total\tkv_max\n' > "$out"
while [ -e runs/queue.pid ]; do
  curl -s -m5 http://llm-host:8809/metrics | awk -v t="$(date +%FT%T)" '
    /^vllm:(num_requests_running|num_requests_waiting|num_preemptions_total|kv_cache_usage_perc)\{/ && /local-model/ {
      n=$1; sub(/\{.*/, "", n); v=$NF; if (n ~ /kv/) { if (v > k) k = v } else s[n] += v }
    END { if (length(s)) printf "%s\t%d\t%d\t%d\t%.3f\n", t, s["vllm:num_requests_running"], s["vllm:num_requests_waiting"], s["vllm:num_preemptions_total"], k }' >> "$out"
  sleep 5
done

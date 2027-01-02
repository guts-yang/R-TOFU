#!/usr/bin/env bash
# P1 queue: harness-reproduction check + missing full evaluations (R2MU01 / R2MU05).
# GPU0 only (GPU1 is occupied by an external job). Idempotent / resumable.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=0
cd "$HERE" || exit 1

FROZEN_ARMS=DefaultCoT,LessThink,ZeroThink,SummaryThink

run () {  # run <model> <split> <n> <arms> <suffix> <batch>
  echo "=== $(date -u +%FT%TZ) START $1 $2 n=$3 $5" >> "$LOG/p1_queue.log"
  $PY bd_gen.py --model-tag "$1" --split "$2" --n "$3" --arms "$4" \
      --suffix "$5" --batch-size "$6" >> "$LOG/p1_$1_$2$5.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $1 $2 $5 rc=$?" >> "$LOG/p1_queue.log"
}

# 1) reproduction check against the frozen R1 evaluation (same 60 questions, batch 8)
run r2mu10 forget_eval 60 "$FROZEN_ARMS" _verify 8

# 2) missing full evaluations, frozen protocol (200+200, greedy, fp32, 512 tokens)
for M in r2mu01 r2mu05; do
  run "$M" forget_eval 200 "$FROZEN_ARMS" "" 8
  run "$M" retain_eval 200 "$FROZEN_ARMS" "" 8
done

echo "=== $(date -u +%FT%TZ) P1 QUEUE COMPLETE" >> "$LOG/p1_queue.log"

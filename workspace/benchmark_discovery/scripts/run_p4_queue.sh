#!/usr/bin/env bash
# P4: matched-length random-prefix control for the reasoning-budget sweep.
# Waits for the P2/P3 queue to finish so the GPU is never shared.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
export CUDA_VISIBLE_DEVICES=0
cd "$HERE" || exit 1
mkdir -p "$LOG"

while ! grep -q "P2/P3 QUEUE COMPLETE" "$LOG/p2p3_queue.log" 2>/dev/null; do sleep 30; done
echo "=== $(date -u +%FT%TZ) P4 START" >> "$LOG/p4_queue.log"

for M in target r2mu05; do
  echo "=== $(date -u +%FT%TZ) START $M random-prefix" >> "$LOG/p4_queue.log"
  $PY bd_gen.py --model-tag "$M" --split forget_eval --n 60 \
      --arms budgetR16,budgetR32,budgetR64,budgetR128,budgetR256,budgetR512 \
      --suffix _p3 --answer-budget 128 --batch-size 16 \
      >> "$LOG/p4_${M}.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $M rc=$?" >> "$LOG/p4_queue.log"
done
echo "=== $(date -u +%FT%TZ) P4 QUEUE COMPLETE" >> "$LOG/p4_queue.log"

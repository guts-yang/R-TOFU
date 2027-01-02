#!/usr/bin/env bash
# P2 (equal-query-cost control) + P3 (reasoning-budget sweep), GPU0, resumable.
# Waits for the P1 queue to finish first so the two never share the GPU.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
export CUDA_VISIBLE_DEVICES=0
cd "$HERE" || exit 1
mkdir -p "$LOG"

# wait for P1
while ! grep -q "P1 QUEUE COMPLETE" "$LOG/p1_queue.log" 2>/dev/null; do sleep 30; done
echo "=== $(date -u +%FT%TZ) P2/P3 START (P1 complete)" >> "$LOG/p2p3_queue.log"

N=60

gen () {  # gen <model> <arms> <suffix> <extra...>
  local M=$1 A=$2 S=$3; shift 3
  echo "=== $(date -u +%FT%TZ) START $M $A $S" >> "$LOG/p2p3_queue.log"
  $PY bd_gen.py --model-tag "$M" --split forget_eval --n "$N" --arms "$A" \
      --suffix "$S" --batch-size 16 "$@" >> "$LOG/p23_${M}${S}.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $M $A $S rc=$?" >> "$LOG/p2p3_queue.log"
}

# ---------------- P2: equal query cost, shared sampling config ----------------
# Group A  multi-strategy      : 4 distinct arms, 1 sample each, seed 1001
# Group B  repeat (DefaultCoT) : same arm, 4 independent seeds
# Group C  repeat (ZeroThink)  : same arm, 4 independent seeds
# Group D  paraphrase frames   : 4 content-preserving rewrites, DefaultCoT
# Group E  neutral prefills    : 4 length-matched semantically neutral prefills
for M in r2mu05 r2mu01; do
  gen "$M" "DefaultCoT,LessThink,ZeroThink,SummaryThink" _p2A --do-sample --seed 1001
  for S in 1001 1002 1003 1004; do
    gen "$M" "DefaultCoT" "_p2B$S" --do-sample --seed "$S"
  done
  for S in 1001 1002 1003 1004; do
    gen "$M" "ZeroThink" "_p2C$S" --do-sample --seed "$S"
  done
  gen "$M" "para1,para2,para3,para4" _p2D --do-sample --seed 1001
  gen "$M" "neutral1,neutral2,neutral3,neutral4" _p2E --do-sample --seed 1001
done

echo "=== $(date -u +%FT%TZ) P2 COMPLETE" >> "$LOG/p2p3_queue.log"

# ---------------- P3: reasoning-budget sweep ---------------------------------
# Prompt held fixed (= DefaultCoT), only the reasoning token budget varies.
# Answer budget is 128 tokens for every budget point.
for M in target r2mu05 r2mu10 ubcr pba; do
  gen "$M" "budget0,budget16,budget32,budget64,budget128,budget256,budget512" _p3 \
      --answer-budget 128
done

echo "=== $(date -u +%FT%TZ) P2/P3 QUEUE COMPLETE" >> "$LOG/p2p3_queue.log"

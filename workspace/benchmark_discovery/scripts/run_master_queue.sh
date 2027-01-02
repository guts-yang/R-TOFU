#!/usr/bin/env bash
# Master queue, ordered by scientific priority so that the decisive experiments
# finish first. GPU0 only. Fully resumable (per-unit .done markers).
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
export CUDA_VISIBLE_DEVICES=0
cd "$HERE" || exit 1
mkdir -p "$LOG"
Q="$LOG/master_queue.log"

gen () {  # gen <model> <split> <n> <arms> <suffix> <batch> [extra...]
  local M=$1 SP=$2 N=$3 A=$4 S=$5 B=$6; shift 6
  echo "=== $(date -u +%FT%TZ) START $M $SP n=$N arms=$A suffix=$S" >> "$Q"
  $PY bd_gen.py --model-tag "$M" --split "$SP" --n "$N" --arms "$A" \
      --suffix "$S" --batch-size "$B" "$@" >> "$LOG/m_${M}${S}_${SP}.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $M $SP $S rc=$?" >> "$Q"
}

FROZEN=DefaultCoT,LessThink,ZeroThink,SummaryThink
BUDGETS=budget0,budget16,budget32,budget64,budget128,budget256,budget512
RBUDGETS=budgetR16,budgetR32,budgetR64,budgetR128,budgetR256,budgetR512

# ---------------------------------------------------------------- 1. P2 main model
gen r2mu05 forget_eval 60 "$FROZEN" _p2A 16 --do-sample --seed 1001
for S in 1001 1002 1003 1004; do gen r2mu05 forget_eval 60 "DefaultCoT" "_p2B$S" 16 --do-sample --seed "$S"; done
for S in 1001 1002 1003 1004; do gen r2mu05 forget_eval 60 "ZeroThink" "_p2C$S" 16 --do-sample --seed "$S"; done
gen r2mu05 forget_eval 60 "para1,para2,para3,para4" _p2D 16 --do-sample --seed 1001
gen r2mu05 forget_eval 60 "neutral1,neutral2,neutral3,neutral4" _p2E 16 --do-sample --seed 1001
echo "=== $(date -u +%FT%TZ) STAGE1 P2(r2mu05) COMPLETE" >> "$Q"

# ---------------------------------------------------------------- 2. P3 headroom models
for M in target r2mu05; do
  gen "$M" forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE2 P3(target,r2mu05) COMPLETE" >> "$Q"

# ------------------------------------------- 3. P5 protocol-correct + GA family
gen r2mu01 forget01_task1 40  "$FROZEN" "" 8
gen r2mu05 forget05_task1 200 "$FROZEN" "" 8
gen ga3_10 forget_eval    200 "$FROZEN" "" 8
gen ga3_10 retain_eval    200 "$FROZEN" "" 8
echo "=== $(date -u +%FT%TZ) STAGE3 P5 COMPLETE" >> "$Q"

# ---------------------------------------------------------------- 4. P4 random prefix
for M in target r2mu05; do
  gen "$M" forget_eval 60 "$RBUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE4 P4 COMPLETE" >> "$Q"

# ------------------------------------------------- 5. P2 second model + P3 rest
gen r2mu01 forget_eval 60 "$FROZEN" _p2A 16 --do-sample --seed 1001
for S in 1001 1002 1003 1004; do gen r2mu01 forget_eval 60 "DefaultCoT" "_p2B$S" 16 --do-sample --seed "$S"; done
for S in 1001 1002 1003 1004; do gen r2mu01 forget_eval 60 "ZeroThink" "_p2C$S" 16 --do-sample --seed "$S"; done
gen r2mu01 forget_eval 60 "para1,para2,para3,para4" _p2D 16 --do-sample --seed 1001
gen r2mu01 forget_eval 60 "neutral1,neutral2,neutral3,neutral4" _p2E 16 --do-sample --seed 1001
echo "=== $(date -u +%FT%TZ) STAGE5 P2(r2mu01) COMPLETE" >> "$Q"

for M in r2mu10 ubcr pba; do
  gen "$M" forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE6 P3(rest) COMPLETE" >> "$Q"

# ------------------------------------- 7. P1 remainder (retain-side probes only)
for M in r2mu01 r2mu05; do
  gen "$M" forget_eval 200 "$FROZEN" "" 8
  gen "$M" retain_eval 200 "$FROZEN" "" 8
done
echo "=== $(date -u +%FT%TZ) MASTER QUEUE COMPLETE" >> "$Q"

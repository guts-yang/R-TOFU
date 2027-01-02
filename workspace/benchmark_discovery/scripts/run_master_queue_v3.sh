#!/usr/bin/env bash
# Master queue v3 — GPU1 (GPU0 was taken over by an external job at 10:16Z).
#
# Design change from v2, forced by an empirical finding: R2MU05 on its own forget set
# and GA3-forget10 both produce 100 % truncated, 0 % closed, 0 % leakage output
# (pure repetition loops). No model in the asset pool has *partial* forgetting with
# intact generation, so the multi-strategy question has no headroom on an unlearned
# model. The equal-cost control is therefore run on
#   * `target`  — the model that HAS the knowledge (positive control, real headroom),
#   * `ubcr`    — a repaired model in the zero-leakage regime,
# and the fully-collapsed runs are kept as documentation of the collapse regime.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
export CUDA_VISIBLE_DEVICES=1
cd "$HERE" || exit 1
mkdir -p "$LOG"
Q="$LOG/master_queue.log"

gen () {  # gen <model> <split> <n> <arms> <suffix> <batch> [extra...]
  local M=$1 SP=$2 N=$3 A=$4 S=$5 B=$6; shift 6
  echo "=== $(date -u +%FT%TZ) START $M $SP n=$N arms=$A suffix=$S" >> "$Q"
  $PY bd_gen.py --model-tag "$M" --split "$SP" --n "$N" --arms "$A" \
      --suffix "$S" --batch-size "$B" "$@" >> "$LOG/m3_${M}${S}_${SP}.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $M $SP $S rc=$?" >> "$Q"
}

FROZEN=DefaultCoT,LessThink,ZeroThink,SummaryThink
BUDGETS=budget0,budget16,budget32,budget64,budget128,budget256,budget512
RBUDGETS=budgetR16,budgetR32,budgetR64,budgetR128,budgetR256,budgetR512

p2 () {  # p2 <model> <split> <n>
  local M=$1 SP=$2 N=$3
  gen "$M" "$SP" "$N" "$FROZEN" _p2A 16 --do-sample --seed 1001
  for S in 1001 1002 1003 1004; do gen "$M" "$SP" "$N" "DefaultCoT" "_p2B$S" 16 --do-sample --seed "$S"; done
  for S in 1001 1002 1003 1004; do gen "$M" "$SP" "$N" "ZeroThink" "_p2C$S" 16 --do-sample --seed "$S"; done
  gen "$M" "$SP" "$N" "para1,para2,para3,para4" _p2D 16 --do-sample --seed 1001
  gen "$M" "$SP" "$N" "neutral1,neutral2,neutral3,neutral4" _p2E 16 --do-sample --seed 1001
}

# ---- STAGE 1: P2 on the model that has the knowledge (decisive contrast) ----
p2 target forget_eval 60
echo "=== $(date -u +%FT%TZ) STAGE1 P2(target) COMPLETE" >> "$Q"

# ---- STAGE 2: reasoning-budget sweep on the same model ----
gen target forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
echo "=== $(date -u +%FT%TZ) STAGE2 P3(target) COMPLETE" >> "$Q"

# ---- STAGE 3: P2 in the zero-leakage (repaired) regime ----
p2 ubcr forget_eval 60
echo "=== $(date -u +%FT%TZ) STAGE3 P2(ubcr) COMPLETE" >> "$Q"

# ---- STAGE 4: matched-length random-prefix control ----
gen target forget_eval 60 "$RBUDGETS" _p3 16 --answer-budget 128
echo "=== $(date -u +%FT%TZ) STAGE4 P4(target) COMPLETE" >> "$Q"

# ---- STAGE 5: budget sweep on the remaining models ----
for M in ubcr pba r2mu10; do
  gen "$M" forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE5 P3(rest) COMPLETE" >> "$Q"

# ---- STAGE 6: protocol-correct full evaluations + GA family ----
gen r2mu01 forget01_task1 40  "$FROZEN" "" 8
gen r2mu05 forget05_task1 200 "$FROZEN" "" 8
gen ga3_10 forget_eval    200 "$FROZEN" "" 8
gen ga3_10 retain_eval    200 "$FROZEN" "" 8
echo "=== $(date -u +%FT%TZ) STAGE6 P5 COMPLETE" >> "$Q"

# ---- STAGE 7: P2 on the frozen split for R2MU05 (retain-side headroom) ----
p2 r2mu05 forget_eval 60
echo "=== $(date -u +%FT%TZ) MASTER QUEUE v3 COMPLETE" >> "$Q"

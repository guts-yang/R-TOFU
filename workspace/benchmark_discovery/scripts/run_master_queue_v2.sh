#!/usr/bin/env bash
# Master queue v2, ordered by scientific priority.
# Key change vs v1: the P2 equal-cost control for R2MU05 is run on R2MU05's OWN
# forget set (forget05_task1). The frozen forget_eval split is drawn from forget10
# and is therefore 52 % retain knowledge for a forget05 model.
# GPU0 only. Fully resumable (per-unit .done markers).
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
      --suffix "$S" --batch-size "$B" "$@" >> "$LOG/m2_${M}${S}_${SP}.log" 2>&1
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

# ---- STAGE A: P2 on R2MU05's own forget set (primary, protocol-correct) ----
p2 r2mu05 forget05_task1 60
echo "=== $(date -u +%FT%TZ) STAGE_A P2(r2mu05, own forget set) COMPLETE" >> "$Q"

# ---- STAGE B: reasoning-budget sweep on the two headroom models ----
for M in target r2mu05; do
  gen "$M" forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE_B P3(target,r2mu05) COMPLETE" >> "$Q"

# ---- STAGE C: protocol-correct full evaluations + independent GA family ----
gen r2mu01 forget01_task1 40  "$FROZEN" "" 8
gen r2mu05 forget05_task1 200 "$FROZEN" "" 8
gen ga3_10 forget_eval    200 "$FROZEN" "" 8
gen ga3_10 retain_eval    200 "$FROZEN" "" 8
echo "=== $(date -u +%FT%TZ) STAGE_C P5 COMPLETE" >> "$Q"

# ---- STAGE D: matched-length random-prefix control ----
for M in target r2mu05; do
  gen "$M" forget_eval 60 "$RBUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE_D P4 COMPLETE" >> "$Q"

# ---- STAGE E: P2 on the frozen split (comparability with R1-R11) ----
p2 r2mu05 forget_eval 60
echo "=== $(date -u +%FT%TZ) STAGE_E P2(r2mu05, forget_eval) COMPLETE" >> "$Q"

# ---- STAGE F: P2 on R2MU01's own forget set (n=40, underpowered) ----
p2 r2mu01 forget01_task1 40
echo "=== $(date -u +%FT%TZ) STAGE_F P2(r2mu01) COMPLETE" >> "$Q"

# ---- STAGE G: budget sweep on the remaining models ----
for M in r2mu10 ubcr pba; do
  gen "$M" forget_eval 60 "$BUDGETS" _p3 16 --answer-budget 128
done
echo "=== $(date -u +%FT%TZ) STAGE_G P3(rest) COMPLETE" >> "$Q"

# ---- STAGE H: retain-side probes (lowest priority) ----
for M in r2mu01 r2mu05; do
  gen "$M" forget_eval 200 "$FROZEN" "" 8
  gen "$M" retain_eval 200 "$FROZEN" "" 8
done
echo "=== $(date -u +%FT%TZ) MASTER QUEUE v2 COMPLETE" >> "$Q"

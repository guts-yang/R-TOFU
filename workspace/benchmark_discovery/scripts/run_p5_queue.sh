#!/usr/bin/env bash
# P5: protocol-correct evaluations.
#  * R2MU01 / R2MU05 scored on their OWN forget set (task_id=1), because the frozen
#    forget_eval split is drawn from forget10 and is therefore 90% / 52% retain
#    knowledge for those two checkpoints.
#  * GA3-forget10 (gradient-ascent family, independent of R2MU) on the frozen split.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
export CUDA_VISIBLE_DEVICES=0
cd "$HERE" || exit 1
mkdir -p "$LOG"

while ! grep -q "P4 QUEUE COMPLETE" "$LOG/p4_queue.log" 2>/dev/null; do sleep 30; done
echo "=== $(date -u +%FT%TZ) P5 START" >> "$LOG/p5_queue.log"

FROZEN_ARMS=DefaultCoT,LessThink,ZeroThink,SummaryThink

run () {  # run <model> <split> <n> <suffix>
  echo "=== $(date -u +%FT%TZ) START $1 $2 n=$3" >> "$LOG/p5_queue.log"
  $PY bd_gen.py --model-tag "$1" --split "$2" --n "$3" --arms "$FROZEN_ARMS" \
      --suffix "$4" --batch-size 8 >> "$LOG/p5_$1_$2.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END   $1 $2 rc=$?" >> "$LOG/p5_queue.log"
}

run r2mu01 forget01_task1 40  ""
run r2mu05 forget05_task1 200 ""
run ga3_10 forget_eval    200 ""
run ga3_10 retain_eval    200 ""

echo "=== $(date -u +%FT%TZ) P5 QUEUE COMPLETE" >> "$LOG/p5_queue.log"

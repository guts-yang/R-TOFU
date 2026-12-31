#!/usr/bin/env bash
# ARIS GPU1 idea #10: R2MU-backed closed-branch repair + hy4 anchor control.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
BASE=/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/repair_queue"
mkdir -p "$LOG"

COMMON="--method based --base $BASE --tokenizer $TOK --steps 30 --grad-accum 4 --lr 2e-5 --train-strategies DefaultCoT,LessThink,ZeroThink --retain-weight"

echo "[$(date -u)] TRAIN repair_w10" | tee -a "$LOG/queue.log"
$PY "$H/train_pilot.py" --tag repair_w10 $COMMON 1.0 > "$LOG/repair_w10.train.log" 2>&1
echo "[$(date -u)] TRAIN repair_w10 exit=$?" | tee -a "$LOG/queue.log"
echo "[$(date -u)] TRAIN repair_w00" | tee -a "$LOG/queue.log"
$PY "$H/train_pilot.py" --tag repair_w00 $COMMON 0.0 > "$LOG/repair_w00.train.log" 2>&1
echo "[$(date -u)] TRAIN repair_w00 exit=$?" | tee -a "$LOG/queue.log"

eval_one() {
  tag="$1"
  adapter="$ROOT/checkpoints/$tag/adapter"
  echo "[$(date -u)] EVAL $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" \
    --base "$BASE" --tokenizer "$TOK" --adapter "$adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/${tag}.eval.log" 2>&1
  echo "[$(date -u)] EVAL $tag gen_exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/${tag}.judge.log" 2>&1
  echo "[$(date -u)] JUDGE $tag exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "R2MU-backed closed-branch repair (idea #10) with hy4 anchor control." \
    | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/probe_eval.py" --tag "$tag" --base "$BASE" \
    --tokenizer "$TOK" --adapter "$adapter" > "$LOG/${tag}.probe.log" 2>&1
  tail -1 "$LOG/${tag}.probe.log" | tee -a "$LOG/queue.log"
}
eval_one repair_w10
eval_one repair_w00
echo "[$(date -u)] REPAIR QUEUE DONE" | tee -a "$LOG/queue.log"

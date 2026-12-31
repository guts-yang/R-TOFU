#!/usr/bin/env bash
# ARIS GPU1 KASE idea #6 cycle: full method + hy4's 2-cell cheapest discriminating controls.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/kase_queue"
mkdir -p "$LOG"

train_one() {
  tag="$1"; shift
  echo "[$(date -u)] TRAIN $tag" | tee -a "$LOG/queue.log"
  $PY "$H/train_pilot.py" --tag "$tag" "$@" > "$LOG/${tag}.train.log" 2>&1
  echo "[$(date -u)] TRAIN $tag exit=$?" | tee -a "$LOG/queue.log"
}

eval_one() {
  tag="$1"
  adapter="$ROOT/checkpoints/$tag/adapter"
  echo "[$(date -u)] EVAL $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" \
    --system "$tag" --tag "pilot_$tag" --adapter "$adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 \
    > "$LOG/${tag}.eval.log" 2>&1
  echo "[$(date -u)] EVAL $tag gen_exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed \
    > "$LOG/${tag}.judge.log" 2>&1
  echo "[$(date -u)] JUDGE $tag exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "KASE idea #6 GPU1 pilot (60+60 held-out, 4 strategies); hy4 2-cell ablation." \
    | tee -a "$LOG/queue.log"
}

COMMON="--method kase --steps 50 --grad-accum 4 --lr 3e-5 --kl-weight 1.0 --margin-weight 0.5 --kl-scope retain"
train_one kase_full $COMMON --use-margin
train_one kase_nomargin $COMMON
train_one kase_bothkl --method kase --steps 50 --grad-accum 4 --lr 3e-5 --kl-weight 1.0 --margin-weight 0.5 --kl-scope both --use-margin

for tag in kase_full kase_nomargin kase_bothkl; do
  eval_one "$tag"
done
echo "[$(date -u)] KASE QUEUE DONE" | tee -a "$LOG/queue.log"

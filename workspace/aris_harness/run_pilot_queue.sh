#!/usr/bin/env bash
# ARIS GPU1 pilot queue: reference GA1+GD, BASED 3-prefix, BASED 1-prefix control, P2R.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/pilot_queue"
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
    --note "GPU1 pilot (60+60 held-out, 4 strategies, LoRA); matched-budget screening." \
    | tee -a "$LOG/queue.log"
}

train_one ga1gd_ref --method ga1gd --steps 80 --grad-accum 4 --lr 2e-5 --grad-ascent-coeff 0.3 --retain-weight 0.6
train_one based_3pref --method based --steps 80 --grad-accum 4 --lr 1e-4 --train-strategies DefaultCoT,LessThink,ZeroThink
train_one based_1pref --method based --steps 80 --grad-accum 4 --lr 1e-4 --train-strategies DefaultCoT
train_one p2r_3pref --method p2r --steps 80 --grad-accum 4 --lr 1e-4 --train-strategies DefaultCoT,LessThink,ZeroThink --state-weight 0.1

for tag in ga1gd_ref based_3pref based_1pref p2r_3pref; do
  eval_one "$tag"
done
echo "[$(date -u)] PILOT QUEUE DONE" | tee -a "$LOG/queue.log"

#!/usr/bin/env bash
# ARIS GPU1 idea #7 cycle: TP-SSR + hy4 sham-KL control + 1-phase KL-weight bracket sweep.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/tpssr_queue"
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
    --note "TP-SSR idea #7 GPU1 pilot (60+60 held-out, 4 strategies); hy4 sham-KL control + bracket sweep." \
    | tee -a "$LOG/queue.log"
}

A="--method tpssr --steps 80 --grad-accum 4 --lr 1e-4 --retain-weight 0.1 --train-strategies DefaultCoT,LessThink,ZeroThink --phase-b-steps 15 --phase-b-lr 1e-5 --phase-b-retain-nll 0.2 --phase-b-guard 1.0"
train_one tpssr_full $A --phase-b-kl 0.05
train_one tpssr_sham $A --phase-b-kl 0.0
train_one kase_kl005 --method kase --steps 50 --grad-accum 4 --lr 3e-5 --retain-weight 0.1 \
  --kl-weight 0.05 --kl-scope retain --margin-weight 0.5 --use-margin
train_one kase_kl020 --method kase --steps 50 --grad-accum 4 --lr 3e-5 --retain-weight 0.1 \
  --kl-weight 0.20 --kl-scope retain --margin-weight 0.5 --use-margin

for tag in tpssr_full tpssr_sham kase_kl005 kase_kl020; do
  eval_one "$tag"
done
echo "[$(date -u)] TP-SSR QUEUE DONE" | tee -a "$LOG/queue.log"

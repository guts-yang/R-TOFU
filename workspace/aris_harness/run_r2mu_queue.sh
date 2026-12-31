#!/usr/bin/env bash
# ARIS GPU1 idea #9: evaluate existing full-parameter R2MU checkpoints under the
# frozen 0-overlap protocol (fundamentally different mechanism from LoRA safe-exit).
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/r2mu_queue"
mkdir -p "$LOG"

eval_one() {
  tag="$1"; base="$2"
  echo "[$(date -u)] EVAL $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" \
    --system "$tag" --tag "pilot_$tag" --base "$base" --tokenizer "$TOK" \
    --n-forget 60 --n-retain 60 --batch-size 8 \
    > "$LOG/${tag}.eval.log" 2>&1
  echo "[$(date -u)] EVAL $tag gen_exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed \
    > "$LOG/${tag}.judge.log" 2>&1
  echo "[$(date -u)] JUDGE $tag exit=$?" | tee -a "$LOG/queue.log"
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "R2MU full-parameter checkpoint evaluated under frozen 0-overlap 60+60 pilot protocol." \
    | tee -a "$LOG/queue.log"
}

eval_one r2mu01 "$CKPT/r2mu-forget01/checkpoint-last"
eval_one r2mu05 "$CKPT/r2mu-forget05/checkpoint-last"
eval_one r2mu10 "$CKPT/r2mu-forget10/checkpoint-last"
echo "[$(date -u)] R2MU QUEUE DONE" | tee -a "$LOG/queue.log"

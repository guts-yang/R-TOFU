#!/usr/bin/env bash
# hy4 R2 required checks: component ablation (retain NLL anchor) + seed replication.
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
LOG="$ROOT/logs/ubcr_ablations"
mkdir -p "$LOG"

echo "[$(date -u)] TRAIN ubcr_sft_only" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag ubcr_sft_only --bridge-mode template --steps 60 --lr 3e-5 \
  --kl-weight 0.0 --retain-nll-weight 0.0 > "$LOG/ubcr_sft_only.train.log" 2>&1
echo "[$(date -u)] TRAIN ubcr_sft_only exit=$?" | tee -a "$LOG/queue.log"
echo "[$(date -u)] TRAIN ubcr_seed2002" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag ubcr_seed2002 --bridge-mode template --steps 60 --lr 3e-5 \
  --kl-weight 0.0 --retain-nll-weight 0.2 --seed 2002 > "$LOG/ubcr_seed2002.train.log" 2>&1
echo "[$(date -u)] TRAIN ubcr_seed2002 exit=$?" | tee -a "$LOG/queue.log"

eval_one() {
  tag="$1"
  echo "[$(date -u)] EVAL $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" \
    --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$tag/adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/${tag}.eval.log" 2>&1
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/${tag}.judge.log" 2>&1
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "UBCR component ablation / seed replication (hy4 R2 required checks)." \
    | tee -a "$LOG/queue.log"
}
eval_one ubcr_sft_only
eval_one ubcr_seed2002
echo "[$(date -u)] ABLATIONS DONE" | tee -a "$LOG/queue.log"

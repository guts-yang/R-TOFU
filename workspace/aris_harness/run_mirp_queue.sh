#!/usr/bin/env bash
# MIRP idea + hy4 permuted-target control on GPU1.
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
LOG="$ROOT/logs/mirp_queue"
mkdir -p "$LOG"

echo "[$(date -u)] TRAIN mirp_parity" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag mirp_parity --bridge-mode self --target-file mirp_targets.jsonl \
  --steps 60 --lr 3e-5 --kl-weight 0.0 --retain-nll-weight 0.2 \
  > "$LOG/mirp_parity.train.log" 2>&1
echo "[$(date -u)] TRAIN mirp_parity exit=$?" | tee -a "$LOG/queue.log"
echo "[$(date -u)] TRAIN mirp_permuted" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag mirp_permuted --bridge-mode self --target-file mirp_targets.jsonl \
  --permute --steps 60 --lr 3e-5 --kl-weight 0.0 --retain-nll-weight 0.2 \
  > "$LOG/mirp_permuted.train.log" 2>&1
echo "[$(date -u)] TRAIN mirp_permuted exit=$?" | tee -a "$LOG/queue.log"

eval_one() {
  tag="$1"
  echo "[$(date -u)] EVAL $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" \
    --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$tag/adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/${tag}.eval.log" 2>&1
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/${tag}.judge.log" 2>&1
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "MIRP membership-inference parity idea + hy4 permuted-target control." \
    | tee -a "$LOG/queue.log"
  $PY "$H/refusal_mi_check.py" --tag "pilot_$tag" --out "refusal_mi_pilot_${tag}.json" \
    | tee -a "$LOG/queue.log"
}
eval_one mirp_parity
eval_one mirp_permuted
echo "[$(date -u)] MIRP QUEUE DONE" | tee -a "$LOG/queue.log"

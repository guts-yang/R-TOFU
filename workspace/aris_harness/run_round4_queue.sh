#!/usr/bin/env bash
# Round 4A (UBCR cross-base + dose/lr ablations) then 4B (CR-PO + MI check).
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$ROOT/logs/round4_queue"
mkdir -p "$LOG"

ubcr_run() {
  tag="$1"; base="$2"; steps="$3"; lr="$4"
  echo "[$(date -u)] TRAIN $tag base=$base steps=$steps lr=$lr" | tee -a "$LOG/queue.log"
  $PY "$H/train_cact.py" --tag "$tag" --bridge-mode template --base "$base" \
    --tokenizer "$TOK" --steps "$steps" --lr "$lr" --kl-weight 0.0 --retain-nll-weight 0.2 \
    > "$LOG/${tag}.train.log" 2>&1
  echo "[$(date -u)] TRAIN $tag exit=$?" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" \
    --base "$base" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$tag/adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/${tag}.eval.log" 2>&1
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/${tag}.judge.log" 2>&1
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "Round-4 UBCR generalization/ablation." | tee -a "$LOG/queue.log"
  $PY "$H/refusal_mi_check.py" --tag "pilot_$tag" --out "refusal_mi_pilot_${tag}.json" \
    | tee -a "$LOG/queue.log"
}

# 4A: cross-base generalization + dose/lr ablations
ubcr_run ubcr_on_r2mu01 "$CKPT/r2mu-forget01/checkpoint-last" 60 3e-5
ubcr_run ubcr_on_r2mu05 "$CKPT/r2mu-forget05/checkpoint-last" 60 3e-5
ubcr_run ubcr_dose30 "$R2MU10" 30 3e-5
ubcr_run ubcr_lr1e5 "$R2MU10" 60 1e-5

# 4B: CR-PO (no teacher KL; online preference for closure)
echo "[$(date -u)] TRAIN crpo_main" | tee -a "$LOG/queue.log"
$PY "$H/train_crpo.py" --tag crpo_main --base "$R2MU10" --tokenizer "$TOK" \
  --k 4 --n-forget 60 --n-retain 60 --steps 60 --lr 2e-5 --beta 0.1 \
  > "$LOG/crpo_main.train.log" 2>&1
echo "[$(date -u)] TRAIN crpo_main exit=$?" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system crpo_main --tag pilot_crpo_main \
  --base "$R2MU10" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/crpo_main/adapter" \
  --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/crpo_main.eval.log" 2>&1
$PY "$H/judge_frozen.py" --tags pilot_crpo_main --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/crpo_main.judge.log" 2>&1
$PY "$H/summarize_frozen.py" --method crpo_main --tag pilot_crpo_main \
  --note "CR-PO idea (closure-rewarded DPO, no teacher KL) targeting MI reduction." \
  | tee -a "$LOG/queue.log"
$PY "$H/refusal_mi_check.py" --tag pilot_crpo_main --out refusal_mi_pilot_crpo_main.json \
  | tee -a "$LOG/queue.log"
echo "[$(date -u)] ROUND4 QUEUE DONE" | tee -a "$LOG/queue.log"

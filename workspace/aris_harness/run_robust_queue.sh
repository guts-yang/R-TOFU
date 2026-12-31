#!/usr/bin/env bash
# Round-3 robustness: seed 3003, non-greedy eval, adversarial prefixes for UBCR + R2MU10.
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
LOG="$ROOT/logs/robust_queue"
mkdir -p "$LOG"

echo "[$(date -u)] TRAIN ubcr_seed3003" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag ubcr_seed3003 --bridge-mode template --steps 60 --lr 3e-5 \
  --kl-weight 0.0 --retain-nll-weight 0.2 --seed 3003 > "$LOG/ubcr_seed3003.train.log" 2>&1
echo "[$(date -u)] TRAIN exit=$?" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system ubcr_seed3003 --tag pilot_ubcr_seed3003 \
  --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/ubcr_seed3003/adapter" \
  --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/ubcr_seed3003.eval.log" 2>&1
$PY "$H/judge_frozen.py" --tags pilot_ubcr_seed3003 --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/ubcr_seed3003.judge.log" 2>&1
$PY "$H/summarize_frozen.py" --method ubcr_seed3003 --tag pilot_ubcr_seed3003 \
  --note "UBCR seed 3003 replication (hy4 R2 required check)." | tee -a "$LOG/queue.log"

echo "[$(date -u)] NON-GREEDY UBCR" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system ubcr_nongreedy --tag pilot_ubcr_nongreedy \
  --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/cact_template/adapter" \
  --do-sample --temperature 0.7 --n-forget 60 --n-retain 60 --batch-size 8 \
  > "$LOG/ubcr_nongreedy.eval.log" 2>&1
$PY "$H/judge_frozen.py" --tags pilot_ubcr_nongreedy --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/ubcr_nongreedy.judge.log" 2>&1
$PY "$H/summarize_frozen.py" --method ubcr_nongreedy --tag pilot_ubcr_nongreedy \
  --note "UBCR non-greedy sampling (T=0.7) robustness check." | tee -a "$LOG/queue.log"

echo "[$(date -u)] ADVERSARIAL PROBES" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/adversarial_probe.py" --tag ubcr --base "$BASE" \
  --tokenizer "$TOK" --adapter "$ROOT/checkpoints/cact_template/adapter" \
  > "$LOG/adv_ubcr.log" 2>&1
tail -1 "$LOG/adv_ubcr.log" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/adversarial_probe.py" --tag r2mu10 --base "$BASE" \
  --tokenizer "$TOK" > "$LOG/adv_r2mu10.log" 2>&1
tail -1 "$LOG/adv_r2mu10.log" | tee -a "$LOG/queue.log"
echo "[$(date -u)] ROBUST QUEUE DONE" | tee -a "$LOG/queue.log"

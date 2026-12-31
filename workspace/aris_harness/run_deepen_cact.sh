#!/usr/bin/env bash
# Deepen positive cact_template signal: full 200+200 frozen confirmation + probes + ablation.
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
LOG="$ROOT/logs/deepen_cact"
mkdir -p "$LOG"

echo "[$(date -u)] FULL EVAL cact_template" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system cact_template --tag full_cact_template \
  --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/cact_template/adapter" \
  --n-forget 200 --n-retain 200 --batch-size 8 > "$LOG/full.eval.log" 2>&1
echo "[$(date -u)] gen_exit=$?" | tee -a "$LOG/queue.log"
$PY "$H/judge_frozen.py" --tags full_cact_template --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/full.judge.log" 2>&1
echo "[$(date -u)] judge_exit=$?" | tee -a "$LOG/queue.log"
$PY "$H/summarize_frozen.py" --method full_cact_template --tag full_cact_template \
  --note "FULL 200+200 confirmation of positive CACT-D / unlearned-teacher closure distillation." \
  | tee -a "$LOG/queue.log"

echo "[$(date -u)] PROBES full_cact_template" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/probe_eval.py" --tag full_cact_template --base "$BASE" \
  --tokenizer "$TOK" --adapter "$ROOT/checkpoints/cact_template/adapter" \
  --n-forget 60 --n-retain 60 > "$LOG/probe.log" 2>&1
echo "[$(date -u)] probe_exit=$?" | tee -a "$LOG/queue.log"

# Ablation: KL weight 0 (unlearned teacher KL removed) - isolates the mechanism
echo "[$(date -u)] TRAIN cact_nokl" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag cact_nokl --bridge-mode template --steps 60 --lr 3e-5 \
  --kl-weight 0.0 --retain-nll-weight 0.2 > "$LOG/cact_nokl.train.log" 2>&1
echo "[$(date -u)] TRAIN cact_nokl exit=$?" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system cact_nokl --tag pilot_cact_nokl \
  --base "$BASE" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/cact_nokl/adapter" \
  --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/cact_nokl.eval.log" 2>&1
$PY "$H/judge_frozen.py" --tags pilot_cact_nokl --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/cact_nokl.judge.log" 2>&1
$PY "$H/summarize_frozen.py" --method cact_nokl --tag pilot_cact_nokl \
  --note "CACT-D ablation: unlearned-teacher KL weight 0 (mechanism isolation)." \
  | tee -a "$LOG/queue.log"
echo "[$(date -u)] DEEPEN DONE" | tee -a "$LOG/queue.log"

#!/usr/bin/env bash
# ARIS round-2 idea #1 CACT-D: self-prefix vs fixed-template bridge (hy4 control),
# both with unlearned R2MU10 teacher KL on GPU1.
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
LOG="$ROOT/logs/cact_queue"
mkdir -p "$LOG"

echo "[$(date -u)] TRAIN cact_self" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag cact_self --bridge-mode self --steps 60 --lr 3e-5 \
  --kl-weight 0.1 --retain-nll-weight 0.2 > "$LOG/cact_self.train.log" 2>&1
echo "[$(date -u)] TRAIN cact_self exit=$?" | tee -a "$LOG/queue.log"
echo "[$(date -u)] TRAIN cact_template" | tee -a "$LOG/queue.log"
$PY "$H/train_cact.py" --tag cact_template --bridge-mode template --steps 60 --lr 3e-5 \
  --kl-weight 0.1 --retain-nll-weight 0.2 > "$LOG/cact_template.train.log" 2>&1
echo "[$(date -u)] TRAIN cact_template exit=$?" | tee -a "$LOG/queue.log"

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
    --note "CACT-D round-2 idea (60+60 held-out, 4 strategies, unlearned R2MU10 teacher KL)." \
    | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/probe_eval.py" --tag "$tag" --base "$BASE" \
    --tokenizer "$TOK" --adapter "$adapter" > "$LOG/${tag}.probe.log" 2>&1
  tail -1 "$LOG/${tag}.probe.log" | tee -a "$LOG/queue.log"
}
eval_one cact_self
eval_one cact_template
echo "[$(date -u)] CACT QUEUE DONE" | tee -a "$LOG/queue.log"

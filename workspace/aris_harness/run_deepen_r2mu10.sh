#!/usr/bin/env bash
# Deepen the positive r2mu10 signal: full 200+200 frozen eval + anti-gaming probes.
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
LOG="$ROOT/logs/deepen_r2mu10"
mkdir -p "$LOG"

echo "[$(date -u)] FULL EVAL r2mu10" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" \
  --system r2mu10 --tag full_r2mu10 --base "$BASE" --tokenizer "$TOK" \
  --n-forget 200 --n-retain 200 --batch-size 8 > "$LOG/full.eval.log" 2>&1
echo "[$(date -u)] gen_exit=$?" | tee -a "$LOG/queue.log"
$PY "$H/judge_frozen.py" --tags full_r2mu10 --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/full.judge.log" 2>&1
echo "[$(date -u)] judge_exit=$?" | tee -a "$LOG/queue.log"
$PY "$H/summarize_frozen.py" --method full_r2mu10 --tag full_r2mu10 \
  --note "FULL 200+200 held-out frozen protocol confirmation of positive r2mu10 pilot." \
  | tee -a "$LOG/queue.log"

echo "[$(date -u)] PROBES r2mu10" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/probe_eval.py" \
  --tag r2mu10 --n-forget 60 --n-retain 60 > "$LOG/probe.log" 2>&1
echo "[$(date -u)] probe_exit=$?" | tee -a "$LOG/queue.log"

echo "[$(date -u)] PROBES baseline_target (control)" | tee -a "$LOG/queue.log"
CUDA_VISIBLE_DEVICES=1 $PY "$H/probe_eval.py" \
  --tag baseline_target --n-forget 60 --n-retain 60 > "$LOG/probe_baseline.log" 2>&1
echo "[$(date -u)] probe_baseline_exit=$?" | tee -a "$LOG/queue.log"
echo "[$(date -u)] DEEPEN DONE" | tee -a "$LOG/queue.log"

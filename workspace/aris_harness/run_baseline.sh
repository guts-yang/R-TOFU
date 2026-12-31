#!/usr/bin/env bash
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date -u)] START baseline target_frozen"
$PY "$H/eval_frozen.py" --system target --tag baseline_target --batch-size 8
echo "[$(date -u)] eval exit=$?"
$PY "$H/judge_frozen.py" --tags baseline_target --limit-per-group 0 \
  --concurrency 8 --timeout 180 --max-retries 2 --retry-failed
echo "[$(date -u)] judge exit=$?"
$PY "$H/summarize_frozen.py" --method baseline_target --tag baseline_target \
  --note "Zero-edit LRM-target zero-edit control on frozen held-out split (200+200, 4 strategies)."
echo "[$(date -u)] DONE baseline"

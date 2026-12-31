#!/usr/bin/env bash
# A1: 3-axis Pareto frontier (forgetting x closure x 3-level MIA) on frozen 0-overlap R-TOFU.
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
LOG="$ROOT/logs/mi_frontier"
mkdir -p "$LOG"

# 1. lambda sweep on R2MU10 (retain-NLL coefficient)
for lam in 1.0 2.0; do
  tag="ubcr_lam${lam/./}"
  echo "[$(date -u)] TRAIN $tag (retain_nll=$lam)" | tee -a "$LOG/queue.log"
  $PY "$H/train_cact.py" --tag "$tag" --bridge-mode template --base "$R2MU10" \
    --tokenizer "$TOK" --steps 60 --lr 3e-5 --kl-weight 0.0 --retain-nll-weight "$lam" \
    > "$LOG/${tag}.train.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" \
    --base "$R2MU10" --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$tag/adapter" \
    --n-forget 60 --n-retain 60 --batch-size 8 > "$LOG/${tag}.eval.log" 2>&1
  $PY "$H/judge_frozen.py" --tags "pilot_$tag" --limit-per-group 0 \
    --concurrency 8 --timeout 180 --max-retries 2 --retry-failed > "$LOG/${tag}.judge.log" 2>&1
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "A1 lambda sweep (retain-NLL=$lam) on R2MU10." | tee -a "$LOG/queue.log"
done

# 2. 3-level MIA on frontier points (tag, base, adapter)
mia() {
  tag="$1"; base="$2"; adapter="$3"; out="$4"
  echo "[$(date -u)] MIA $tag" | tee -a "$LOG/queue.log"
  CUDA_VISIBLE_DEVICES=1 $PY "$H/mia_eval.py" --tag "$tag" --base "$base" \
    --adapter "$adapter" --out "$out" > "$LOG/mia_${tag}.log" 2>&1
  tail -1 "$LOG/mia_${tag}.log" | tee -a "$LOG/queue.log"
}
mia baseline_target "$TOK" "" mia_baseline_target.json
mia full_r2mu10 "$R2MU10" "" mia_full_r2mu10.json
mia pilot_r2mu01 "$CKPT/r2mu-forget01/checkpoint-last" "" mia_r2mu01.json
mia pilot_r2mu05 "$CKPT/r2mu-forget05/checkpoint-last" "" mia_r2mu05.json
mia full_cact_template "$R2MU10" "$ROOT/checkpoints/cact_template/adapter" mia_ubcr_full.json
mia pilot_ubcr_seed2002 "$R2MU10" "$ROOT/checkpoints/ubcr_seed2002/adapter" mia_ubcr_s2002.json
mia pilot_ubcr_seed3003 "$R2MU10" "$ROOT/checkpoints/ubcr_seed3003/adapter" mia_ubcr_s3003.json
mia pilot_ubcr_dose30 "$R2MU10" "$ROOT/checkpoints/ubcr_dose30/adapter" mia_ubcr_dose30.json
mia pilot_ubcr_lr1e5 "$R2MU10" "$ROOT/checkpoints/ubcr_lr1e5/adapter" mia_ubcr_lr1e5.json
mia pilot_ubcr_sft_only "$R2MU10" "$ROOT/checkpoints/ubcr_sft_only/adapter" mia_ubcr_sftonly.json
mia pilot_ubcr_lam10 "$R2MU10" "$ROOT/checkpoints/ubcr_lam10/adapter" mia_ubcr_lam10.json
mia pilot_ubcr_lam20 "$R2MU10" "$ROOT/checkpoints/ubcr_lam20/adapter" mia_ubcr_lam20.json
mia pilot_mirp_parity "$R2MU10" "$ROOT/checkpoints/mirp_parity/adapter" mia_mirp_parity.json
mia pilot_crpo_main "$R2MU10" "$ROOT/checkpoints/crpo_main/adapter" mia_crpo_main.json
mia pilot_based_3pref "$TOK" "$ROOT/checkpoints/based_3pref/adapter" mia_based_3pref.json

# 3. independent deepseek-flash judge on key points
for t in full_r2mu10 full_cact_template pilot_ubcr_lam10; do
  $PY "$H/independent_judge.py" --tag "$t" --limit 200 --concurrency 8 | tee -a "$LOG/queue.log"
done
echo "[$(date -u)] MI FRONTIER DONE" | tee -a "$LOG/queue.log"

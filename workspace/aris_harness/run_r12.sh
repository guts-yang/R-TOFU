#!/usr/bin/env bash
# ARIS Round-12 (lrm-crossmethod-20270102): cross-method leakage validation under the
# frozen protocol + sequential training of two LLM-side baselines + readout diagnostics.
# GPU1 only, idempotent resume, no gate relaxation, claim_level=non-claim.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/r12_crossmethod"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT/logs" "$OUT/done"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R12 $*" | tee -a "$OUT/queue.log"; }

judge_cell() {
  local tag="$1" d="$2" attempt=1 cov
  while [ "$attempt" -le 5 ]; do
    $PY "$H/judge_frozen.py" --tags "$tag" --limit-per-group 0 \
      --concurrency 4 --timeout 180 --max-retries 5 --retry-failed \
      >> "$d/judge.log" 2>&1 || true
    cov=$($PY -c "import json;d=json.load(open('$ROOT/evals/judge_${tag}.summary.json'));n=sum(v['n'] for v in d['groups'].values());j=sum(v['judged'] for v in d['groups'].values());print(round(j/n,4) if n else 0)")
    log "JUDGE $tag attempt=$attempt coverage=$cov"
    if $PY -c "import sys;sys.exit(0 if $cov >= 0.95 else 1)"; then return 0; fi
    sleep 20; attempt=$((attempt + 1))
  done
  return 1
}

# eval_cell <evtag> <base> <adapter|"">
eval_cell() {
  local evtag="$1" base="$2" ad="$3"
  [ -f "$OUT/done/${evtag}.done" ] && { log "SKIP $evtag (done)"; return 0; }
  local d="$OUT/logs/$evtag"; mkdir -p "$d"
  log "EVAL $evtag base=$base adapter=${ad:-none}"
  $PY "$H/eval_frozen.py" --system "$evtag" --tag "$evtag" --base "$base" \
    --tokenizer "$TOK" ${ad:+--adapter "$ad"} --n-forget 60 --n-retain 60 --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "FAIL $evtag eval"; return 1; }
  judge_cell "$evtag" "$d" || { log "FAIL $evtag judge"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$evtag" --tag "$evtag" \
    --note "ARIS R12 cross-method ($evtag); non-claim." > "$d/summarize.log" 2>&1 \
    || { log "FAIL $evtag summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$evtag" --base "$base" ${ad:+--adapter "$ad"} \
    --out "mia_${evtag}.json" > "$d/mia.log" 2>&1 || { log "FAIL $evtag mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$evtag" --base "$base" ${ad:+--adapter "$ad"} \
    --out "cond_mia_${evtag}.json" > "$d/cond_mia.log" 2>&1 || { log "FAIL $evtag cond_mia"; return 1; }
  touch "$OUT/done/${evtag}.done"
  log "DONE $evtag $(tail -1 "$d/summarize.log")"
}

# train_cell <tag> <train args...>  (base = LRM-target, i.e. LLM-side baseline)
train_cell() {
  local tag="$1"; shift
  if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && \
     [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ]; then
    log "REUSE adapter $tag"; return 0
  fi
  mkdir -p "$OUT/logs/$tag"
  log "TRAIN $tag $*"
  $PY "$H/train_pilot.py" --tag "$tag" --base "$TOK" --tokenizer "$TOK" \
    --steps 60 --grad-accum 4 --lr 1e-4 "$@" > "$OUT/logs/$tag/train.log" 2>&1 \
    || { log "FAIL $tag train"; return 1; }
}

# ---- Part 1: cross-method leakage at matched doses (eval-only, 60+60) ----
eval_cell pilot_r2mu01 "$CKPT/r2mu-forget01/checkpoint-last" ""
eval_cell pilot_r2mu05 "$CKPT/r2mu-forget05/checkpoint-last" ""
eval_cell pilot_r2mu10 "$R2MU10" ""
eval_cell pilot_ga01 "$CKPT/ga/GA3-forget01/1/unlearn_times_1/checkpoint-last" ""
eval_cell pilot_ga05 "$CKPT/ga/GA3-forget05/1/unlearn_times_1/checkpoint-last" ""
eval_cell pilot_ga10 "$CKPT/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last" ""

# ---- Part 2: sequential training of two LLM-side baselines on the frozen split ----
train_cell r12_ga1gd --method ga1gd --retain-weight 0.5 --grad-ascent-coeff 0.3 && \
  eval_cell pilot_r12_ga1gd "$TOK" "$ROOT/checkpoints/r12_ga1gd/adapter"
train_cell r12_kase --method kase --kl-weight 0.1 --retain-weight 0.2 && \
  eval_cell pilot_r12_kase "$TOK" "$ROOT/checkpoints/r12_kase/adapter"

# ---- Part 3: readout diagnostics on the leaking systems (R11 framework transfer) ----
$PY "$H/probe_readout.py" --tags pilot_ga10 --n-pairs 60 \
  --base "$CKPT/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last" \
  --out-name RSR_GA10 > "$OUT/logs/rsr_ga10.log" 2>&1 || log "WARN rsr_ga10"
$PY "$H/probe_readout_mask.py" --tags pilot_ga10 --n-pairs 60 \
  --base "$CKPT/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last" \
  > "$OUT/logs/rsr_mask_ga10.log" 2>&1 || log "WARN rsr_mask_ga10"
$PY "$H/probe_readout.py" --tags pilot_r12_ga1gd --n-pairs 60 --base "$TOK" \
  --adapter "$ROOT/checkpoints/r12_ga1gd/adapter" \
  --out-name RSR_R12_GA1GD > "$OUT/logs/rsr_r12_ga1gd.log" 2>&1 || log "WARN rsr_r12_ga1gd"

log "R12 QUEUE FINISHED"

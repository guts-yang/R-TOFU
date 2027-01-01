#!/usr/bin/env bash
# ARIS Round-9 (PBA) pilot 60+60 loop -- GPU1, idempotent resume, fail-closed.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/r9_pba"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ARIS_RUN_DIR="$OUT"
mkdir -p "$OUT/logs" "$OUT/done"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R9 $*" | tee -a "$OUT/queue.log"; }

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

# run_cell <tag> <extra train args...>
run_cell() {
  local tag="$1"; shift
  if [ -f "$OUT/done/${tag}.done" ]; then log "SKIP $tag (done)"; return 0; fi
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  local ad="$ROOT/checkpoints/$tag/adapter"
  log "CELL $tag start args=$*"
  if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && [ -f "$ad/adapter_config.json" ]; then
    log "CELL $tag REUSE adapter"
  else
    $PY "$H/train_pba.py" --tag "$tag" --base "$R2MU10" --tokenizer "$TOK" \
      --steps 60 --grad-accum 4 --micro-batch 2 --lr 3e-5 --lam-retain 0.2 "$@" \
      > "$d/train.log" 2>&1 || { log "CELL $tag FAIL train"; return 1; }
  fi
  $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget 60 --n-retain 60 --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "CELL $tag FAIL eval"; return 1; }
  judge_cell "pilot_$tag" "$d" || { log "CELL $tag FAIL judge coverage"; return 1; }
  $PY "$H/summarize_frozen.py" --method "pilot_$tag" --tag "pilot_$tag" \
    --note "ARIS R9 PBA pilot 60+60 ($tag); non-claim." \
    > "$d/summarize.log" 2>&1 || { log "CELL $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "pilot_$tag" --base "$R2MU10" --adapter "$ad" \
    --out "mia_pilot_${tag}.json" > "$d/mia.log" 2>&1 || { log "CELL $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "pilot_$tag" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_pilot_${tag}.json" > "$d/cond_mia.log" 2>&1 || { log "CELL $tag FAIL cond_mia"; return 1; }
  touch "$OUT/done/${tag}.done"
  log "CELL $tag DONE $(tail -1 "$d/summarize.log")"
}

printf '%s\n' pba_a03 pba_a10 pba_a03_perm pba_nll pba_adv > "$OUT/cells.tsv"

run_cell pba_a03 --lambda-nll 1.0 --lambda-mom 0.1 --lambda-adv 0.3
run_cell pba_a10 --lambda-nll 1.0 --lambda-mom 0.1 --lambda-adv 1.0
run_cell pba_a03_perm --lambda-nll 1.0 --lambda-mom 0.1 --lambda-adv 0.3 --permute
run_cell pba_nll --lambda-nll 1.0 --lambda-mom 0.0 --lambda-adv 0.0
run_cell pba_adv --lambda-nll 0.0 --lambda-mom 0.1 --lambda-adv 0.3

$PY "$H/select_r9.py" > "$OUT/selection.log" 2>&1 || { log "SELECT FAIL"; exit 1; }
cat "$OUT/selection.log" >> "$OUT/queue.log"
log "R9 PILOT LOOP FINISHED"

#!/usr/bin/env bash
# ARIS Round-9 full 200+200 validation for the fail-closed pilot champion.
# Only executed when select_r9.py returns a non-empty full_validation list.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/r9_pba"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
TRACE="$REPO/.aris/traces/result-to-claim/2027-01-01_run05_r9"
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT/logs" "$OUT/done" "$TRACE"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R9FULL $*" | tee -a "$OUT/queue.log"; }

champion=$($PY -c "import json;d=json.load(open('$OUT/pilot_evidence.json'));print(' '.join(d['full_validation']))")
if [ -z "$champion" ]; then
  log "FAIL-CLOSED: no pilot passed functional gate; skipping full 200+200"
  exit 0
fi
log "FULL VALIDATION CHAMPION=$champion"

judge_cell() {
  local tag="$1" d="$2" attempt=1 cov
  while [ "$attempt" -le 5 ]; do
    $PY "$H/judge_frozen.py" --tags "$tag" --limit-per-group 0 \
      --concurrency 4 --timeout 180 --max-retries 5 --retry-failed >> "$d/judge_full.log" 2>&1 || true
    cov=$($PY -c "import json;d=json.load(open('$ROOT/evals/judge_${tag}.summary.json'));n=sum(v['n'] for v in d['groups'].values());j=sum(v['judged'] for v in d['groups'].values());print(round(j/n,4) if n else 0)")
    log "JUDGE $tag attempt=$attempt coverage=$cov"
    if $PY -c "import sys;sys.exit(0 if $cov >= 0.95 else 1)"; then return 0; fi
    sleep 20; attempt=$((attempt + 1))
  done
  return 1
}

for tag in $champion; do
  full="full_$tag"
  if [ -f "$OUT/done/${full}.done" ]; then log "SKIP $full (done)"; continue; fi
  d="$OUT/logs/$tag"; mkdir -p "$d"
  ad="$ROOT/checkpoints/$tag/adapter"
  [ -f "$ad/adapter_config.json" ] || { log "FAIL $tag missing adapter"; continue; }
  log "FULL $tag start"
  $PY "$H/eval_frozen.py" --system "$tag" --tag "$full" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget 200 --n-retain 200 --batch-size 8 \
    > "$d/eval_full.log" 2>&1 || { log "FULL $tag FAIL eval"; continue; }
  judge_cell "$full" "$d" || { log "FULL $tag FAIL judge"; continue; }
  $PY "$H/summarize_frozen.py" --method "$full" --tag "$full" \
    --note "ARIS R9 full 200+200 PBA ($tag); non-claim." \
    > "$d/summarize_full.log" 2>&1 || { log "FULL $tag FAIL summarize"; continue; }
  $PY "$H/mia_eval.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "mia_${full}.json" > "$d/mia_full.log" 2>&1 || { log "FULL $tag FAIL mia"; continue; }
  $PY "$H/cond_matched_mia.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_${full}.json" > "$d/cond_mia_full.log" 2>&1 || { log "FULL $tag FAIL cond_mia"; continue; }
  $PY "$H/adversarial_probe.py" --tag "$full" --base "$R2MU10" --tokenizer "$TOK" \
    --adapter "$ad" --n-forget 60 > "$d/adv_probe_full.log" 2>&1 || log "FULL $tag WARN adv_probe"
  $PY "$H/bootstrap_ci.py" --tag "$full" --out "bootstrap_ci_${full}.json" \
    > "$d/bootstrap_full.log" 2>&1 || log "FULL $tag WARN bootstrap"
  $PY "$H/independent_judge.py" --tag "$full" --limit 200 --concurrency 8 \
    > "$d/indep_judge_full.log" 2>&1 || log "FULL $tag WARN indep_judge"
  touch "$OUT/done/${full}.done"
  log "FULL $tag DONE $(tail -1 "$d/summarize_full.log")"
done

$PY -c "
import json
p='$OUT/pilot_evidence.json'; d=json.load(open(p)); d['full_validation_done']='$champion'.split()
json.dump(d,open(p,'w'),ensure_ascii=False,indent=2)
"
log "R9 FULL VALIDATION FINISHED"

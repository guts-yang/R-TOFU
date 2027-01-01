#!/usr/bin/env bash
# ARIS Round-7 innovation ideas loop (lrm-innov-20270101).
# Idea-evidence gate: pilot 5 idea/control cells -> rank -> full 200+200
# validation of top ideas -> cross-family reviewer gate packet.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
BASE_OUT=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm
OUT="$BASE_OUT/innov_r7"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
export PYTHONPATH="$H"
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT/logs" "$OUT/done"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$OUT/queue.log"; }

judge_cell() {
  local tag="$1" d="$2" attempt=1 cov
  while [ "$attempt" -le 5 ]; do
    $PY "$H/judge_frozen.py" --tags "$tag" --limit-per-group 0 \
      --concurrency 4 --timeout 180 --max-retries 5 --retry-failed \
      >> "$d/judge.log" 2>&1 || true
    cov=$($PY -c "import json;d=json.load(open('$ROOT/evals/judge_${tag}.summary.json'));n=sum(v['n'] for v in d['groups'].values());j=sum(v['judged'] for v in d['groups'].values());print(round(j/n,4) if n else 0)")
    log "JUDGE $tag attempt=$attempt coverage=$cov"
    if $PY -c "import sys;sys.exit(0 if $cov >= 0.95 else 1)"; then return 0; fi
    sleep 20
    attempt=$((attempt + 1))
  done
  return 1
}

# run_idea <tag> <idea> <full:0|1> <indep:0|1>
run_idea() {
  local tag="$1" idea="$2" full="$3" indep="$4"
  if [ -f "$OUT/done/${tag}.done" ]; then log "SKIP $tag (done)"; return 0; fi
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  local evtag; if [ "$full" = "1" ]; then evtag="full_$tag"; else evtag="pilot_$tag"; fi
  log "IDEA $tag idea=$idea full=$full"
  if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && \
     [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ]; then
    log "IDEA $tag REUSE adapter"
  else
    $PY "$H/train_innov.py" --tag "$tag" --idea "$idea" --lam-retain 0.5 \
      --steps 60 --lr 3e-5 > "$d/train.log" 2>&1 || { log "IDEA $tag FAIL train"; return 1; }
  fi
  local ad="$ROOT/checkpoints/$tag/adapter"
  local nf=60 nr=60
  [ "$full" = "1" ] && nf=200 && nr=200
  $PY "$H/eval_frozen.py" --system "$tag" --tag "$evtag" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget "$nf" --n-retain "$nr" --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "IDEA $tag FAIL eval"; return 1; }
  judge_cell "$evtag" "$d" || { log "IDEA $tag FAIL judge coverage"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$evtag" --tag "$evtag" \
    --note "ARIS R7 innovation idea=$idea ($evtag); non-claim." \
    > "$d/summarize.log" 2>&1 || { log "IDEA $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "mia_${evtag}.json" > "$d/mia.log" 2>&1 || { log "IDEA $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_${evtag}.json" > "$d/cond_mia.log" 2>&1 || { log "IDEA $tag FAIL cond_mia"; return 1; }
  if [ "$full" = "1" ]; then
    $PY "$H/adversarial_probe.py" --tag "$evtag" --base "$R2MU10" --tokenizer "$TOK" \
      --adapter "$ad" --n-forget 60 > "$d/adv_probe.log" 2>&1 || log "IDEA $tag WARN adv_probe"
    $PY "$H/bootstrap_ci.py" --tag "$evtag" --out "bootstrap_ci_${evtag}.json" \
      > "$d/bootstrap.log" 2>&1 || log "IDEA $tag WARN bootstrap"
    if [ "$indep" = "1" ]; then
      $PY "$H/independent_judge.py" --tag "$evtag" --limit 200 --concurrency 8 \
        > "$d/indep_judge.log" 2>&1 || log "IDEA $tag WARN indep_judge"
    fi
  fi
  touch "$OUT/done/${tag}.done"
  log "IDEA $tag DONE $(tail -1 "$d/summarize.log")"
}

printf '%s\n' udc udc_perm scdc scdc_perm udc_cap > "$OUT/cells.tsv"
# Wave 1: pilot idea-evidence gate (5 cells, ~20-25 min each).
while IFS= read -r t; do [ -n "$t" ] && run_idea "$t" "$t" 0 0; done < "$OUT/cells.tsv"
$PY "$H/select_innov.py" > "$OUT/selection.log" 2>&1 || { log "SELECT FAIL"; exit 1; }
cat "$OUT/selection.log" >> "$OUT/queue.log"
# Wave 2: full 200+200 validation of top ideas (pilot reuse, then full eval).
while IFS= read -r t; do
  [ -n "$t" ] || continue
  run_idea "$t" "$t" 1 1
done < <($PY -c "import json;print('\n'.join(json.load(open('$OUT/idea_evidence.json'))['full_validation']))")
$PY "$H/report_innov.py" > "$OUT/report_build.log" 2>&1 || log "REPORT FAIL"
log "ROUND-7 INNOVATION LOOP FINISHED"

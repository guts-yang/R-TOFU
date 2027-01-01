#!/usr/bin/env bash
# ARIS overnight closed loop (lrm-overnight-20261231): CAP-UBCR innovation
# on the frozen 0-overlap R-TOFU / GPU1 protocol.
#
# Closed loop: preflight -> UBCR anchor -> Wave A (mechanism + controls)
#   -> feedback selection -> Wave B (dose ablation + seed replication)
#   -> final champion -> Wave C (full 200+200 validation, independent judge,
#      MIA + conditional matched-pair MIA, adversarial probe, bootstrap CI)
#   -> reviewer gate packet (hy4/deepseek-flash cross-family, no self-acquittal).
#
# Idempotent: each cell writes $OUT/done/<tag>.done; restart resumes safely.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
OUT=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm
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

preflight() {
  log "PREFLIGHT start"
  [ -x "$PY" ] || { log "PREFLIGHT FAIL: python env missing"; exit 1; }
  [ -d "$R2MU10" ] || { log "PREFLIGHT FAIL: R2MU10 missing"; exit 1; }
  [ -d "$TOK" ] || { log "PREFLIGHT FAIL: tokenizer missing"; exit 1; }
  [ -f "$ROOT/split/split_manifest.json" ] || { log "PREFLIGHT FAIL: split missing"; exit 1; }
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
  [ "${used:-99999}" -lt 1000 ] || { log "PREFLIGHT FAIL: GPU1 busy (${used} MiB)"; exit 1; }
  $PY -c "import torch,peft,sklearn; assert torch.cuda.is_available(); print('env OK', torch.__version__)" || exit 1
  log "PREFLIGHT PASS (GPU1 free, ${used} MiB)"
}

parse_spec() {
  local t="$1"
  MODE=matched; DOSE=0.20; LAM=0.2; SEED=1001
  if [[ "$t" =~ ^cap_([mra])([0-9]+) ]]; then
    case "${BASH_REMATCH[1]}" in
      m) MODE=matched ;; r) MODE=random ;; a) MODE=anti_matched ;;
    esac
    DOSE="0.${BASH_REMATCH[2]}"
  else
    log "SPEC FAIL: unknown tag $t"; return 1
  fi
  [[ "$t" =~ _lam([0-9]+) ]] && LAM="0.${BASH_REMATCH[1]}"
  [[ "$t" =~ _s([0-9]+) ]] && SEED="${BASH_REMATCH[1]}"
  return 0
}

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

run_cell() {
  local tag="$1"
  if [ -f "$OUT/done/${tag}.done" ]; then log "SKIP $tag (done)"; return 0; fi
  parse_spec "$tag" || return 1
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  log "CELL $tag mode=$MODE dose=$DOSE lam_retain=$LAM seed=$SEED"
  if [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ] && \
     [ -f "$ROOT/checkpoints/$tag/train_summary.json" ]; then
    log "CELL $tag REUSE adapter"
  else
    $PY "$H/train_cap.py" --tag "$tag" --mode "$MODE" --dose "$DOSE" \
      --lam-retain "$LAM" --seed "$SEED" --steps 60 --lr 3e-5 \
      > "$d/train.log" 2>&1 || { log "CELL $tag FAIL train"; return 1; }
  fi
  $PY "$H/eval_frozen.py" --system "$tag" --tag "pilot_$tag" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$tag/adapter" --n-forget 60 --n-retain 60 \
    --batch-size 8 > "$d/eval.log" 2>&1 || { log "CELL $tag FAIL eval"; return 1; }
  judge_cell "pilot_$tag" "$d" || { log "CELL $tag FAIL judge coverage"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$tag" --tag "pilot_$tag" \
    --note "Overnight CAP-UBCR ($MODE, dose=$DOSE, lam_retain=$LAM, seed=$SEED); non-claim diagnostic." \
    > "$d/summarize.log" 2>&1 || { log "CELL $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "pilot_$tag" --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/$tag/adapter" --out "mia_pilot_$tag.json" \
    > "$d/mia.log" 2>&1 || { log "CELL $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "pilot_$tag" --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/$tag/adapter" --out "cond_mia_pilot_$tag.json" \
    > "$d/cond_mia.log" 2>&1 || { log "CELL $tag FAIL cond_mia"; return 1; }
  touch "$OUT/done/${tag}.done"
  log "CELL $tag DONE $(tail -1 "$d/summarize.log")"
}

preflight

# Anchors: conditional matched-pair MIA on frozen UBCR_full (200+200 and 60+60 pilot subset).
if [ ! -f "$ROOT/evals/cond_mia_full_cact_template.json" ]; then
  log "ANCHOR cond_mia UBCR_full (200+200)"
  $PY "$H/cond_matched_mia.py" --tag full_cact_template --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/cact_template/adapter" \
    > "$OUT/logs/anchor_cond_mia.log" 2>&1 || log "ANCHOR FAIL (non-blocking)"
fi
if [ ! -f "$ROOT/evals/cond_mia_anchor60.json" ]; then
  log "ANCHOR cond_mia UBCR_full (60+60 pilot subset)"
  $PY "$H/cond_matched_mia.py" --tag full_cact_template --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/cact_template/adapter" --n-per-group 60 \
    --out cond_mia_anchor60.json > "$OUT/logs/anchor_cond_mia60.log" 2>&1 \
    || log "ANCHOR60 FAIL (non-blocking)"
fi

# Wave A: mechanism + causal controls (pre-registered).
printf '%s\n' cap_m10 cap_m20 cap_m35 cap_r20 cap_a20 > "$OUT/cells.tsv"
while IFS= read -r t; do [ -n "$t" ] && run_cell "$t"; done < "$OUT/cells.tsv"
$PY "$H/select_champion.py" --wave A > "$OUT/wave_a_selection.log" 2>&1 || { log "SELECT A FAIL"; exit 1; }
log "WAVE A DONE $(tail -2 "$OUT/wave_a_selection.log" | tr '\n' ' ')"

# Wave B: feedback-driven dose ablation + seed replication + dose-matched control.
while IFS= read -r t; do
  [ -n "$t" ] || continue
  printf '%s\n' "$t" >> "$OUT/cells.tsv"
  run_cell "$t"
done < "$OUT/wave_b.tsv"
$PY "$H/select_champion.py" --wave final > "$OUT/final_selection.log" 2>&1 || { log "SELECT FINAL FAIL"; exit 1; }
cat "$OUT/final_selection.log" >> "$OUT/queue.log"
CHAMP=$($PY -c "import json;print(json.load(open('$OUT/champion.json'))['champion']['tag'])")
log "CHAMPION $CHAMP"

# Wave C: full 200+200 frozen-protocol validation of champion.
FULL_TAG="full_$CHAMP"
if [ ! -f "$OUT/done/${FULL_TAG}.done" ]; then
  d="$OUT/logs/$FULL_TAG"; mkdir -p "$d"
  log "WAVE C full eval $FULL_TAG"
  $PY "$H/eval_frozen.py" --system "$CHAMP" --tag "$FULL_TAG" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$CHAMP/adapter" --n-forget 200 --n-retain 200 \
    --batch-size 8 > "$d/eval.log" 2>&1 || log "WAVE C FAIL eval"
  judge_cell "$FULL_TAG" "$d" || log "WAVE C FAIL judge coverage"
  $PY "$H/summarize_frozen.py" --method "$FULL_TAG" --tag "$FULL_TAG" \
    --note "Overnight CAP-UBCR champion full 200+200 validation; non-claim diagnostic." \
    > "$d/summarize.log" 2>&1 || log "WAVE C FAIL summarize"
  $PY "$H/mia_eval.py" --tag "$FULL_TAG" --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/$CHAMP/adapter" --out "mia_$FULL_TAG.json" \
    > "$d/mia.log" 2>&1 || log "WAVE C FAIL mia"
  $PY "$H/cond_matched_mia.py" --tag "$FULL_TAG" --base "$R2MU10" \
    --adapter "$ROOT/checkpoints/$CHAMP/adapter" --out "cond_mia_$FULL_TAG.json" \
    > "$d/cond_mia.log" 2>&1 || log "WAVE C FAIL cond_mia"
  $PY "$H/independent_judge.py" --tag "$FULL_TAG" --limit 200 --concurrency 24 \
    > "$d/indep_judge.log" 2>&1 || log "WAVE C FAIL indep_judge"
  $PY "$H/adversarial_probe.py" --tag "$FULL_TAG" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ROOT/checkpoints/$CHAMP/adapter" --n-forget 60 \
    > "$d/adv_probe.log" 2>&1 || log "WAVE C FAIL adv_probe"
  $PY "$H/bootstrap_ci.py" --tag "$FULL_TAG" --out "bootstrap_ci_$FULL_TAG.json" \
    > "$d/bootstrap.log" 2>&1 || log "WAVE C FAIL bootstrap"
  touch "$OUT/done/${FULL_TAG}.done"
fi

$PY "$H/report_overnight.py" > "$OUT/report_build.log" 2>&1 || log "REPORT FAIL"
log "OVERNIGHT LOOP FINISHED (champion=$CHAMP; run /auto-review-loop-llm with cross-family reviewer for verdict)"

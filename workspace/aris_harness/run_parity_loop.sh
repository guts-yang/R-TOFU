#!/usr/bin/env bash
# ARIS Round-6 closed loop (lrm-parity-20270101): same-pool full 200+200 causal
# comparison (matched/random/anti-matched) + retain-anchor frontier + seed
# replication + OOD gate + cross-family reviewer gate.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
BASE_OUT=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm
OUT="$BASE_OUT/parity_r6"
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
  [ -x "$PY" ] && [ -d "$R2MU10" ] && [ -d "$TOK" ] || { log "PREFLIGHT FAIL paths"; exit 1; }
  [ -f "$ROOT/split/split_manifest.json" ] || { log "PREFLIGHT FAIL split"; exit 1; }
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
  [ "${used:-99999}" -lt 1000 ] || { log "PREFLIGHT FAIL GPU1 busy (${used} MiB)"; exit 1; }
  [ -f "$ROOT/evals/cond_mia_full_cact_template.json" ] || { log "PREFLIGHT FAIL UBCR anchor"; exit 1; }
  log "PREFLIGHT PASS (GPU1 ${used} MiB, UBCR anchor present)"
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

# run_full <tag> <mode> <dose> <lam> <seed> <train:0|1> <indep:0|1>
run_full() {
  local tag="$1" mode="$2" dose="$3" lam="$4" seed="$5" do_train="$6" do_indep="$7"
  local full="full_$tag"
  if [ -f "$OUT/done/${tag}.done" ]; then log "SKIP $tag (done)"; return 0; fi
  # Reuse an already-validated full 200+200 chain (e.g. cap_m20_lam50 from R5).
  if [ -f "$ROOT/results/full_${tag}.json" ] && \
     [ -f "$ROOT/evals/cond_mia_full_${tag}.json" ] && \
     [ -f "$ROOT/evals/adv_probe_full_${tag}.json" ] && \
     [ -f "$ROOT/evals/bootstrap_ci_full_${tag}.json" ]; then
    touch "$OUT/done/${tag}.done"
    log "REUSE full_${tag} (validated chain from prior round)"
    return 0
  fi
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  log "FULL $tag mode=$mode dose=$dose lam_retain=$lam seed=$seed train=$do_train"
  if [ "$do_train" = "1" ]; then
    if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && \
       [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ]; then
      log "FULL $tag REUSE adapter"
    else
      $PY "$H/train_cap.py" --tag "$tag" --mode "$mode" --dose "$dose" \
        --lam-retain "$lam" --seed "$seed" --steps 60 --lr 3e-5 \
        > "$d/train.log" 2>&1 || { log "FULL $tag FAIL train"; return 1; }
    fi
  else
    [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ] || { log "FULL $tag FAIL missing adapter"; return 1; }
  fi
  local ad="$ROOT/checkpoints/$tag/adapter"
  $PY "$H/eval_frozen.py" --system "$tag" --tag "$full" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget 200 --n-retain 200 --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "FULL $tag FAIL eval"; return 1; }
  judge_cell "$full" "$d" || { log "FULL $tag FAIL judge coverage"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$full" --tag "$full" \
    --note "ARIS R6 same-pool full 200+200 ($mode, dose=$dose, lam=$lam, seed=$seed); non-claim." \
    > "$d/summarize.log" 2>&1 || { log "FULL $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "mia_$full.json" > "$d/mia.log" 2>&1 || { log "FULL $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_$full.json" > "$d/cond_mia.log" 2>&1 || { log "FULL $tag FAIL cond_mia"; return 1; }
  $PY "$H/adversarial_probe.py" --tag "$full" --base "$R2MU10" --tokenizer "$TOK" \
    --adapter "$ad" --n-forget 60 > "$d/adv_probe.log" 2>&1 || { log "FULL $tag FAIL adv_probe"; return 1; }
  $PY "$H/bootstrap_ci.py" --tag "$full" --out "bootstrap_ci_$full.json" \
    > "$d/bootstrap.log" 2>&1 || { log "FULL $tag FAIL bootstrap"; return 1; }
  if [ "$do_indep" = "1" ]; then
    $PY "$H/independent_judge.py" --tag "$full" --limit 200 --concurrency 8 \
      > "$d/indep_judge.log" 2>&1 || log "FULL $tag WARN indep_judge"
  fi
  touch "$OUT/done/${tag}.done"
  log "FULL $tag DONE $(tail -1 "$d/summarize.log")"
}

preflight

# Wave 1: same-pool full causal comparison (matched already complete -> reuse).
run_full cap_m20_lam50 matched    0.20 0.50 1001 0 0
# Controls must match champion's lambda=0.50 (only assignment differs).
run_full cap_r20_lam50 random     0.20 0.50 1001 1 0
run_full cap_a20_lam50 anti_matched 0.20 0.50 1001 1 0

# Wave 2: retain-anchor / dose frontier (new training + full validation).
run_full cap_m20_lam100 matched   0.20 1.00 1001 1 0
run_full cap_m20_lam200 matched   0.20 2.00 1001 1 0
run_full cap_m10_lam50  matched   0.10 0.50 1001 1 0

# Feedback: select frontier winner under frozen strict + OOD gates.
$PY "$H/select_parity.py" > "$OUT/selection.log" 2>&1 || { log "SELECT FAIL"; exit 1; }
cat "$OUT/selection.log" >> "$OUT/queue.log"
WIN=$($PY -c "import json;print(json.load(open('$OUT/winner.json'))['tag'])")
MODE=$($PY -c "import json;print(json.load(open('$OUT/winner.json'))['mode'])")
DOSE=$($PY -c "import json;print(json.load(open('$OUT/winner.json'))['dose'])")
LAM=$($PY -c "import json;print(json.load(open('$OUT/winner.json'))['lam'])")
log "WINNER $WIN (mode=$MODE dose=$DOSE lam=$LAM)"

# Wave 3: seed-2002 replication of winner + independent cross-family metric judge.
run_full "${WIN}_s2002" "$MODE" "$DOSE" "$LAM" 2002 1 1

$PY "$H/report_parity.py" > "$OUT/report_build.log" 2>&1 || log "REPORT FAIL"
log "ROUND-6 LOOP FINISHED (winner=$WIN; run cross-family reviewer gate)"

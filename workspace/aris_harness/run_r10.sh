#!/usr/bin/env bash
# ARIS Round-10 queue (lrm-pba-deep-20270102): PBA deepening + new mechanisms.
# GPU1 only, idempotent resume, hard stop at the pre-registered cutoff.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/r10_pba"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
CKPT=/jizhicfs/chenyliao/lrm-unlearning/checkpoints
R2MU10="$CKPT/r2mu-forget10/checkpoint-last"
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
DEADLINE="2027-01-02T08:00:00Z"
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ARIS_RUN_DIR="$OUT"
mkdir -p "$OUT/logs" "$OUT/done"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R10 $*" | tee -a "$OUT/queue.log"; }

past_deadline() { [ "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \> "$DEADLINE" ]; }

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

# chain <evtag> <adapter_tag> <full:0|1> <indep:0|1>
chain() {
  local evtag="$1" atag="$2" full="$3" indep="$4"
  local d="$OUT/logs/$evtag"; mkdir -p "$d"
  local ad="$ROOT/checkpoints/$atag/adapter"
  [ -f "$ad/adapter_config.json" ] || { log "FAIL $evtag missing adapter ($atag)"; return 1; }
  local nf=60 nr=60; [ "$full" = "1" ] && nf=200 && nr=200
  $PY "$H/eval_frozen.py" --system "$atag" --tag "$evtag" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget "$nf" --n-retain "$nr" --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "FAIL $evtag eval"; return 1; }
  judge_cell "$evtag" "$d" || { log "FAIL $evtag judge"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$evtag" --tag "$evtag" \
    --note "ARIS R10 ($evtag); non-claim." > "$d/summarize.log" 2>&1 \
    || { log "FAIL $evtag summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "mia_${evtag}.json" > "$d/mia.log" 2>&1 || { log "FAIL $evtag mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_${evtag}.json" > "$d/cond_mia.log" 2>&1 || { log "FAIL $evtag cond_mia"; return 1; }
  if [ "$full" = "1" ]; then
    $PY "$H/adversarial_probe.py" --tag "$evtag" --base "$R2MU10" --tokenizer "$TOK" \
      --adapter "$ad" --n-forget 60 > "$d/adv_probe.log" 2>&1 || log "WARN $evtag adv_probe"
    $PY "$H/bootstrap_ci.py" --tag "$evtag" --out "bootstrap_ci_${evtag}.json" \
      > "$d/bootstrap.log" 2>&1 || log "WARN $evtag bootstrap"
    if [ "$indep" = "1" ]; then
      $PY "$H/independent_judge.py" --tag "$evtag" --limit 200 --concurrency 8 \
        > "$d/indep_judge.log" 2>&1 || log "WARN $evtag indep_judge"
    fi
  fi
  log "DONE $evtag $(tail -1 "$d/summarize.log")"
}

# reuse_cell <adapter_tag> <full:0|1> <indep:0|1>
reuse_cell() {
  local atag="$1" full="$2" indep="$3"
  local evtag="pilot_$atag"; [ "$full" = "1" ] && evtag="full_$atag"
  [ -f "$OUT/done/${evtag}.done" ] && { log "SKIP $evtag (done)"; return 0; }
  past_deadline && { log "DEADLINE reached, skip $evtag"; return 0; }
  chain "$evtag" "$atag" "$full" "$indep" && touch "$OUT/done/${evtag}.done"
}

# train_cell <tag> <script> <train args...>
train_cell() {
  local tag="$1" script="$2"; shift 2
  if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && \
     [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ]; then
    log "REUSE adapter $tag"; return 0
  fi
  mkdir -p "$OUT/logs/$tag"
  log "TRAIN $tag $script $*"
  $PY "$H/$script" --tag "$tag" --base "$R2MU10" --tokenizer "$TOK" \
    --steps 60 --grad-accum 4 --micro-batch 2 --lr 3e-5 --lam-retain 0.2 "$@" \
    > "$OUT/logs/$tag/train.log" 2>&1 || { log "FAIL $tag train"; return 1; }
}

# ---- Track A1: full-scale matched permutation control (decisive causal test) ----
reuse_cell pba_a20_perm 1 1
# ---- Track B1: HSP pilots (L3 attack) + controls ----
for spec in "hsp_k8|--idea hsp --k-dirs 8 --lambda-sub 0.3" \
            "hsp_k8_rand|--idea hsp --k-dirs 8 --lambda-sub 0.3 --rand-dirs" \
            "hsp_k8_perm|--idea hsp --k-dirs 8 --lambda-sub 0.3 --permute" \
            "hsp_only|--idea hsp --k-dirs 8 --lambda-sub 0.3 --no-nll"; do
  tag="${spec%%|*}"; args="${spec#*|}"
  past_deadline && { log "DEADLINE reached, skip $tag"; break; }
  [ -f "$OUT/done/pilot_${tag}.done" ] && { log "SKIP pilot_$tag (done)"; continue; }
  train_cell "$tag" train_r10.py $args || continue
  chain "pilot_$tag" "$tag" 0 0 && touch "$OUT/done/pilot_${tag}.done"
done
# ---- Track B2: OGP pilots (OOD attack) + controls ----
for spec in "ogp_matched|--idea ogp --ogp-mode matched" \
            "ogp_random|--idea ogp --ogp-mode random" \
            "ogp_perm|--idea ogp --ogp-mode perm"; do
  tag="${spec%%|*}"; args="${spec#*|}"
  past_deadline && { log "DEADLINE reached, skip $tag"; break; }
  [ -f "$OUT/done/pilot_${tag}.done" ] && { log "SKIP pilot_$tag (done)"; continue; }
  train_cell "$tag" train_r10.py $args || continue
  chain "pilot_$tag" "$tag" 0 0 && touch "$OUT/done/pilot_${tag}.done"
done
# ---- Track A2: full-scale ablations ----
reuse_cell pba_a20_adv0 1 0
reuse_cell pba_nll 1 0
# ---- Track A3: multi-seed replication (pilot first) ----
for s in 2002 3003; do
  tag="pba_a20_s$s"
  past_deadline && { log "DEADLINE reached, skip $tag"; break; }
  [ -f "$OUT/done/pilot_${tag}.done" ] && { log "SKIP pilot_$tag (done)"; continue; }
  train_cell "$tag" train_pba.py --lambda-nll 1.0 --lambda-mom 0.3 --lambda-adv 2.0 --seed "$s" || continue
  chain "pilot_$tag" "$tag" 0 0 && touch "$OUT/done/pilot_${tag}.done"
done

$PY "$H/select_r10.py" > "$OUT/selection.log" 2>&1 || log "SELECT FAIL"
cat "$OUT/selection.log" >> "$OUT/queue.log"
log "R10 QUEUE FINISHED"

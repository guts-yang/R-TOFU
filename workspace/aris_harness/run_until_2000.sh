#!/usr/bin/env bash
# ARIS master orchestrator: runs Round-6 -> cross-family gate -> Round-7
# innovation ideas loop -> cross-family gate -> optional extra replication,
# with a hard wall-clock cutoff at 20:00 CST (12:00 UTC).
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm"
CUTOFF_UTC=$(date -u -d '2027-01-01 12:00:00' +%s)
LAUNCH_UTC=$(date -u -d '2027-01-01 11:00:00' +%s)
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] MASTER $*" | tee -a "$OUT/master.log"; }
secs_left() { echo $((CUTOFF_UTC - $(date -u +%s))); }

cross_family_gate() {
  local prompt="$1" trace="$2" claims="$3" verdict_file="$4"
  if [ ! -f "$prompt" ]; then log "GATE SKIP missing $prompt"; return 1; fi
  if [ "$(secs_left)" -lt 300 ]; then log "GATE SKIP near cutoff"; return 1; fi
  mkdir -p "$trace"
  log "GATE start $trace"
  local attempt=1
  while [ "$attempt" -le 3 ]; do
    $PY "$H/cross_family_review.py" --prompt-file "$prompt" --trace-dir "$trace" \
      --model hy4 --api-key-env LLM_API_KEY --reviewer-family hunyuan \
      > "$trace/call.log" 2>&1 && break
    log "GATE retry $attempt $trace"
    sleep 10
    attempt=$((attempt + 1))
  done
  local v
  v=$($PY -c "
import json,re
s=open('$trace/response.txt').read()
m=re.search(r'\{.*\}', s, re.S)
d=json.loads(m.group(0)) if m else {}
open('$verdict_file','w').write(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
print(d.get('claim_supported','unknown'), d.get('confidence','unknown'))
")
  log "GATE verdict $trace: $v"
  {
    echo "# CLAIMS FROM RESULTS"
    echo
    echo "- verdict: $(echo "$v" | awk '{print $1}')"
    echo "- reviewer: hy4 (hunyuan family) — SAME-FAMILY DIAGNOSTIC ONLY"
    echo "- ARIS acceptance gate: REVIEW_UNAVAILABLE(cross-family); executor=hunyuan, hy4 cannot acquit"
    echo "- trace: $trace"
    echo "- structured verdict: $verdict_file"
    echo "- claim_level: non-claim"
  } > "$claims"
}

log "MASTER start; cutoff 20:00 CST (12:00 UTC), $(secs_left)s left"

# 1. Wait for Round-6 parity loop to finish.
while pgrep -f "run_parity_loop.sh" >/dev/null 2>&1; do
  if [ "$(secs_left)" -lt 600 ]; then log "STOP waiting R6 near cutoff"; exit 0; fi
  sleep 60
done
log "Round-6 loop ended; report=$(test -f "$OUT/parity_r6/PARITY_REPORT.md" && echo present || echo missing)"

# 2. Round-6 cross-family reviewer gate.
cross_family_gate "$OUT/parity_r6/reviewer_prompt.txt" \
  "$REPO/.aris/traces/result-to-claim/2027-01-01_run02" \
  "$OUT/parity_r6/CLAIMS_FROM_RESULTS.md" "$OUT/parity_r6/REVIEWER_VERDICT.json"

# 3. Round-7 innovation ideas loop (if enough time remains).
if [ "$(secs_left)" -gt 9000 ]; then
  log "Round-7 innovation loop start; $(secs_left)s left"
  bash "$H/run_innov_loop.sh"
  log "Round-7 innovation loop ended; $(secs_left)s left"
  cross_family_gate "$OUT/innov_r7/reviewer_prompt.txt" \
    "$REPO/.aris/traces/result-to-claim/2027-01-01_run03" \
    "$OUT/innov_r7/CLAIMS_FROM_RESULTS.md" "$OUT/innov_r7/REVIEWER_VERDICT.json"
else
  log "SKIP Round-7 (insufficient time: $(secs_left)s)"
fi

# 4. Optional supplementary seed-2002 replication if >90 min remain before cutoff.
if [ "$(secs_left)" -gt 5400 ]; then
  log "Supplementary seed-2002 replication start; $(secs_left)s left"
  IDEAFILE="$OUT/innov_r7/idea_evidence.json"
  if [ -f "$IDEAFILE" ]; then
    BEST=$($PY -c "import json;d=json.load(open('$IDEAFILE'));print((d.get('full_validation') or ['udc'])[0])")
    log "Replicating best idea $BEST on seed 2002 (full 200+200)"
    $PY "$H/train_innov.py" --tag "${BEST}_s2002" --idea "$BEST" --lam-retain 0.5 \
      --seed 2002 --steps 60 --lr 3e-5 > "$OUT/logs/${BEST}_s2002.train.log" 2>&1
    $PY "$H/eval_frozen.py" --system "${BEST}_s2002" --tag "full_${BEST}_s2002" \
      --base /jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last \
      --tokenizer /jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target \
      --adapter "/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/checkpoints/${BEST}_s2002/adapter" \
      --n-forget 200 --n-retain 200 --batch-size 8 > "$OUT/logs/${BEST}_s2002.eval.log" 2>&1
    $PY "$H/judge_frozen.py" --tags "full_${BEST}_s2002" --limit-per-group 0 \
      --concurrency 4 --timeout 180 --max-retries 5 --retry-failed \
      > "$OUT/logs/${BEST}_s2002.judge.log" 2>&1
    $PY "$H/mia_eval.py" --tag "full_${BEST}_s2002" \
      --out "mia_full_${BEST}_s2002.json" > "$OUT/logs/${BEST}_s2002.mia.log" 2>&1
    $PY "$H/cond_matched_mia.py" --tag "full_${BEST}_s2002" \
      --out "cond_mia_full_${BEST}_s2002.json" > "$OUT/logs/${BEST}_s2002.cond.log" 2>&1
    $PY "$H/adversarial_probe.py" --tag "full_${BEST}_s2002" \
      > "$OUT/logs/${BEST}_s2002.adv.log" 2>&1
    log "Supplementary replication done ($(secs_left)s left)"
  fi
fi

{
  echo "# ARIS 执行总览（截至 $(date -u +%Y-%m-%dT%H:%M:%SZ) UTC）"
  echo
  echo "- 第 5 轮 lrm-overnight-20261231：完成，champion=cap_m20_lam50，verdict=partial（gpt-6-luna）"
  echo "- 第 6 轮 lrm-parity-20270101：$(test -f "$OUT/parity_r6/PARITY_REPORT.md" && echo 完成 || echo 未完成)"
  echo "- 第 7 轮 lrm-innov-20270101：$(test -f "$OUT/innov_r7/INNOV_REPORT.md" && echo 完成 || echo 未完成)"
  echo "- hy4 同家族诊断 trace：$REPO/.aris/traces/result-to-claim/（acceptance gate = REVIEW_UNAVAILABLE(cross-family)）"
  echo "- 全部数字 claim_level=non-claim；未通过严格门槛不得升级主张"
} > "$OUT/MASTER_STATUS.md"
log "MASTER finished; $(secs_left)s left before 20:00 CST"

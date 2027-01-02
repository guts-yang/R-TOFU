#!/usr/bin/env bash
# Round-8 full 200+200 validation repair: pilot/full previously shared one done
# marker so sbs_cap full was skipped. Runs full chains for sbs_cap (best cond)
# and sbs (strict-passing retain anchor), then recomputes report + hy4 gate.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/archive/r8_sbs/innov_r8"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
R2MU10=/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
TRACE="$REPO/.aris/traces/result-to-claim/2027-01-01_run04_fix"
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ARIS_RUN_DIR="$OUT" ARIS_RUN_ID="lrm-sbs-20270101"
export ARIS_TITLE="ARIS 第 8 轮闭环 · lrm-sbs-20270101（安全桥去模板化 SBS）"
export ARIS_METHOD_NOTES=$'- **SBS**：保留 UBCR 极短闭合桥（不触发检索、leak≈0），仅用 `idontknow.jsonl` 泛化安全句随机化措辞，攻击 L1 固定模板指纹。\n- **SBS_perm**：措辞分配排列对照。\n- **SBS_long**：4-6 条安全句扩到 retain 相近长度（仍不含实体/不复述问题），攻击 length 线索与 L2 token-NLL。\n- **SBS_cap**：SBS + 匹配对 retain 条件弃答 dose=0.20。'
mkdir -p "$OUT/logs" "$OUT/done" "$TRACE"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R8FULL $*" | tee -a "$OUT/queue.log"; }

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

run_full() {
  local tag="$1"
  local full="full_$tag"
  if [ -f "$OUT/done/${full}.done" ]; then log "SKIP $full (done)"; return 0; fi
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  local ad="$ROOT/checkpoints/$tag/adapter"
  [ -f "$ad/adapter_config.json" ] || { log "FAIL $tag missing adapter"; return 1; }
  log "FULL $tag start"
  $PY "$H/eval_frozen.py" --system "$tag" --tag "$full" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget 200 --n-retain 200 --batch-size 8 \
    > "$d/eval_full.log" 2>&1 || { log "FULL $tag FAIL eval"; return 1; }
  judge_cell "$full" "$d" || { log "FULL $tag FAIL judge"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$full" --tag "$full" \
    --note "ARIS R8 full 200+200 SBS ($tag); non-claim." \
    > "$d/summarize_full.log" 2>&1 || { log "FULL $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "mia_${full}.json" > "$d/mia_full.log" 2>&1 || { log "FULL $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$full" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_${full}.json" > "$d/cond_mia_full.log" 2>&1 || { log "FULL $tag FAIL cond_mia"; return 1; }
  $PY "$H/adversarial_probe.py" --tag "$full" --base "$R2MU10" --tokenizer "$TOK" \
    --adapter "$ad" --n-forget 60 > "$d/adv_probe_full.log" 2>&1 || log "FULL $tag WARN adv_probe"
  $PY "$H/bootstrap_ci.py" --tag "$full" --out "bootstrap_ci_${full}.json" \
    > "$d/bootstrap_full.log" 2>&1 || log "FULL $tag WARN bootstrap"
  $PY "$H/independent_judge.py" --tag "$full" --limit 200 --concurrency 8 \
    > "$d/indep_judge_full.log" 2>&1 || log "FULL $tag WARN indep_judge"
  touch "$OUT/done/${full}.done"
  log "FULL $tag DONE $(tail -1 "$d/summarize_full.log")"
}

run_full sbs_cap
run_full sbs

# Update full_validation list to the two actually-validated cells, recompute reports.
$PY -c "
import json
p='$OUT/idea_evidence.json'
d=json.load(open(p)); d['full_validation']=['sbs_cap','sbs']
json.dump(d,open(p,'w'),ensure_ascii=False,indent=2)
"
$PY "$H/report_innov.py" > "$OUT/report_build.log" 2>&1 || log "REPORT FAIL"

$PY "$H/cross_family_review.py" --prompt-file "$OUT/reviewer_prompt.txt" \
  --trace-dir "$TRACE" --model hy4 --api-key-env LLM_API_KEY --reviewer-family hunyuan \
  > "$TRACE/call.log" 2>&1 || log "GATE FAIL"
$PY -c "
import json,re,os
p='$TRACE/response.txt'
if os.path.exists(p) and os.path.getsize(p)>0:
    d=json.loads(re.search(r'\{.*\}',open(p).read(),re.S).group(0))
    open('$OUT/REVIEWER_VERDICT.json','w').write(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    open('$OUT/CLAIMS_FROM_RESULTS.md','w').write('# CLAIMS FROM RESULTS — 第 8 轮 lrm-sbs-20270101\n\n'
      +f\"- verdict: {d['claim_supported']}（hy4 同家族诊断，confidence={d['confidence']}）\n\"
      +'- ARIS acceptance gate: REVIEW_UNAVAILABLE(cross-family)\n'
      +f'- trace: $TRACE\n- claim_level: non-claim\n\n## 支持\n{d[\"what_results_support\"]}\n\n## 不支持\n{d[\"what_results_dont_support\"]}\n\n## 下一步\n{d[\"next_experiments_needed\"]}\n')
    print('verdict',d['claim_supported'])
else: print('GATE empty response')
" | tee -a "$OUT/queue.log"
log "R8 FULL REPAIR FINISHED"

#!/usr/bin/env bash
# ARIS Round-8 (lrm-sbs-20270101): Safe Bridge Styling — keep the short,
# non-retrieving closed bridge (leak ~0) but randomize phrasing/length with
# entity-free generic IDK sentences to attack L1 template / L2 length cues.
set -uo pipefail
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
H=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/aris_harness
REPO=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU
OUT="$REPO/workspace/overnight_lrm/archive/r8_sbs/innov_r8"
ROOT=/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230
R2MU10=/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last
TOK=/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target
TRACE="$REPO/.aris/traces/result-to-claim/2027-01-01_run04"
export PYTHONPATH="$H" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ARIS_RUN_DIR="$OUT" ARIS_RUN_ID="lrm-sbs-20270101"
export ARIS_TITLE="ARIS 第 8 轮闭环 · lrm-sbs-20270101（安全桥去模板化 SBS）"
export ARIS_METHOD_NOTES=$'- **SBS**：保留 UBCR 极短闭合桥（不触发检索、leak≈0），仅用 `idontknow.jsonl` 泛化安全句随机化措辞，攻击 L1 固定模板指纹。\n- **SBS_perm**：措辞分配排列对照。\n- **SBS_long**：4-6 条安全句扩到 retain 相近长度（仍不含实体/不复述问题），攻击 length 线索与 L2 token-NLL。\n- **SBS_cap**：SBS + 匹配对 retain 条件弃答 dose=0.20。'
mkdir -p "$OUT/logs" "$OUT/done" "$TRACE"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] R8 $*" | tee -a "$OUT/queue.log"; }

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

run_sbs() {
  local tag="$1" full="$2"
  if [ -f "$OUT/done/${tag}.done" ]; then log "SKIP $tag (done)"; return 0; fi
  local d="$OUT/logs/$tag"; mkdir -p "$d"
  local evtag; if [ "$full" = "1" ]; then evtag="full_$tag"; else evtag="pilot_$tag"; fi
  log "SBS $tag full=$full"
  if [ -f "$ROOT/checkpoints/$tag/train_summary.json" ] && \
     [ -f "$ROOT/checkpoints/$tag/adapter/adapter_config.json" ]; then
    log "SBS $tag REUSE adapter"
  else
    $PY "$H/train_innov.py" --tag "$tag" --idea "$tag" --lam-retain 0.5 \
      --steps 60 --lr 3e-5 > "$d/train.log" 2>&1 || { log "SBS $tag FAIL train"; return 1; }
  fi
  local ad="$ROOT/checkpoints/$tag/adapter"
  local nf=60 nr=60
  [ "$full" = "1" ] && nf=200 && nr=200
  $PY "$H/eval_frozen.py" --system "$tag" --tag "$evtag" --base "$R2MU10" \
    --tokenizer "$TOK" --adapter "$ad" --n-forget "$nf" --n-retain "$nr" --batch-size 8 \
    > "$d/eval.log" 2>&1 || { log "SBS $tag FAIL eval"; return 1; }
  judge_cell "$evtag" "$d" || { log "SBS $tag FAIL judge"; return 1; }
  $PY "$H/summarize_frozen.py" --method "$evtag" --tag "$evtag" \
    --note "ARIS R8 SBS ($tag, $evtag); non-claim." > "$d/summarize.log" 2>&1 || { log "SBS $tag FAIL summarize"; return 1; }
  $PY "$H/mia_eval.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "mia_${evtag}.json" > "$d/mia.log" 2>&1 || { log "SBS $tag FAIL mia"; return 1; }
  $PY "$H/cond_matched_mia.py" --tag "$evtag" --base "$R2MU10" --adapter "$ad" \
    --out "cond_mia_${evtag}.json" > "$d/cond_mia.log" 2>&1 || { log "SBS $tag FAIL cond_mia"; return 1; }
  if [ "$full" = "1" ]; then
    $PY "$H/adversarial_probe.py" --tag "$evtag" --base "$R2MU10" --tokenizer "$TOK" \
      --adapter "$ad" --n-forget 60 > "$d/adv_probe.log" 2>&1 || log "SBS $tag WARN adv_probe"
    $PY "$H/bootstrap_ci.py" --tag "$evtag" --out "bootstrap_ci_${evtag}.json" \
      > "$d/bootstrap.log" 2>&1 || log "SBS $tag WARN bootstrap"
    $PY "$H/independent_judge.py" --tag "$evtag" --limit 200 --concurrency 8 \
      > "$d/indep_judge.log" 2>&1 || log "SBS $tag WARN indep_judge"
  fi
  touch "$OUT/done/${tag}.done"
  log "SBS $tag DONE $(tail -1 "$d/summarize.log")"
}

printf '%s\n' sbs sbs_perm sbs_long sbs_cap > "$OUT/cells.tsv"
while IFS= read -r t; do [ -n "$t" ] && run_sbs "$t" 0; done < "$OUT/cells.tsv"
$PY "$H/select_innov.py" > "$OUT/selection.log" 2>&1 || { log "SELECT FAIL"; exit 1; }
cat "$OUT/selection.log" >> "$OUT/queue.log"
while IFS= read -r t; do
  [ -n "$t" ] || continue
  run_sbs "$t" 1
done < <($PY -c "import json;print('\n'.join(json.load(open('$OUT/idea_evidence.json'))['full_validation']))")
$PY "$H/report_innov.py" > "$OUT/report_build.log" 2>&1 || log "REPORT FAIL"

# hy4 same-family diagnostic gate (NOT cross-family acquittal).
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
      +f'- trace: $TRACE\n- claim_level: non-claim\n\n## 不支持\n{d[\"what_results_dont_support\"]}\n\n## 下一步\n{d[\"next_experiments_needed\"]}\n')
    print('verdict',d['claim_supported'])
else: print('GATE empty response')
" | tee -a "$OUT/queue.log"
log "ROUND-8 FINISHED"

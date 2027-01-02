#!/usr/bin/env bash
# Echo-guarded full-text judging, prioritised.
set -u
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
HERE=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts
J=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/judge
LOG=/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/logs
cd "$HERE" || exit 1
mkdir -p "$J" "$LOG"

UNL=r2mu10,ubcr,pba,sbs,cap_ubcr,cap_a20,cap_a20_s2002,cap_m10,cap_m20_lam100,cap_m20_lam200,cap_r20,pba_adv0,pba_nll,pba_perm,sbs_cap

echo "=== $(date -u +%FT%TZ) JUDGE stage1: flagged rows of all 15 unlearned methods" >> "$LOG/judge_queue.log"
$PY bd_judge_full.py --methods "$UNL" --modes full --concurrency 8 --flagged-only \
    --out "$J/judge_guarded_flagged.jsonl" >> "$LOG/judge_flagged.log" 2>&1
echo "=== $(date -u +%FT%TZ) JUDGE stage1 done rc=$?" >> "$LOG/judge_queue.log"

echo "=== $(date -u +%FT%TZ) JUDGE stage2: target, all 800 rows" >> "$LOG/judge_queue.log"
$PY bd_judge_full.py --methods target --modes full --concurrency 8 \
    --out "$J/judge_guarded_target.jsonl" >> "$LOG/judge_target.log" 2>&1
echo "=== $(date -u +%FT%TZ) JUDGE stage2 done rc=$?" >> "$LOG/judge_queue.log"

echo "=== $(date -u +%FT%TZ) JUDGE stage3: r2mu10+ubcr full coverage" >> "$LOG/judge_queue.log"
$PY bd_judge_full.py --methods r2mu10,ubcr --modes full --concurrency 8 \
    --out "$J/judge_guarded_r2mu10_ubcr.jsonl" >> "$LOG/judge_r2mu10_ubcr.log" 2>&1
echo "=== $(date -u +%FT%TZ) JUDGE stage3 done rc=$?" >> "$LOG/judge_queue.log"

echo "=== $(date -u +%FT%TZ) JUDGE stage4: target CoT-only + answer-only" >> "$LOG/judge_queue.log"
$PY bd_judge_full.py --methods target --modes cot,answer --arms DefaultCoT --concurrency 8 \
    --out "$J/judge_guarded_target_regions.jsonl" >> "$LOG/judge_target_regions.log" 2>&1
echo "=== $(date -u +%FT%TZ) JUDGE QUEUE COMPLETE" >> "$LOG/judge_queue.log"

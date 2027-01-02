#!/usr/bin/env python3
"""Compile R12 cross-method leakage report + hy4 diagnostic packet."""
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r12_crossmethod")
REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RES = EVALS.parent / "results"
TRACE = REPO / ".aris" / "traces" / "result-to-claim" / "2027-01-02_run14_r12"

CELLS = [
    ("R2MU forget01", "pilot_r2mu01"), ("R2MU forget05", "pilot_r2mu05"),
    ("R2MU forget10", "pilot_r2mu10"),
    ("GA3 forget01", "pilot_ga01"), ("GA3 forget05", "pilot_ga05"),
    ("GA3 forget10", "pilot_ga10"),
    ("GA+retain-NLL (new)", "pilot_r12_ga1gd"), ("KASE teacher-KL (new)", "pilot_r12_kase"),
    ("UBCR (anchor)", "full_cact_template"), ("PBA a20", "full_pba_a20"),
]


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def row(name, tag):
    r = load(RES / f"{tag}.json") if not tag.startswith("pilot_") else \
        load(RES / f"{tag}.json")
    ev = load(EVALS / f"eval_{tag}.summary.json")
    gm = load(EVALS / f"mia_{tag}.json")
    cm = load(EVALS / f"cond_mia_{tag}.json")
    if not (r and ev):
        return None
    d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    return {
        "name": name, "tag": tag,
        "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"),
        "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
        "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
        "global_l3": gm.get("level3_hidden_probe_auc"),
        "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
        "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
    }


def main():
    rows = [x for x in (row(n, t) for n, t in CELLS) if x]
    rsr = {k: load(OUT / f"{k}.json") for k in ("RSR_GA10", "RSR_R12_GA1GD", "RSR_MASK_GA10")}
    out = {"run_id": "lrm-crossmethod-20270102",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "claim_level": "non-claim", "acceptance_gate": "REVIEW_UNAVAILABLE(cross-family)",
           "frozen_protocol": "0-overlap seed1001, 200+200 split, 4 strategies greedy fp32, GPU1, hy4 judge",
           "rows": rows,
           "readout_transfer": {k: v.get("systems", {}) for k, v in rsr.items() if v},
           "reviewer_status": "PENDING_HY4_SAME_FAMILY_DIAGNOSTIC"}
    (OUT / "R12_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["name", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "global_l2", "global_l3", "cond_l2", "cond_l3", "cond_mean"]
    lines = ["# ARIS 第 12 轮闭环 · lrm-crossmethod-20270102（跨方法泄漏验证 + LLM 侧基线顺序训练）", "",
             f"Generated: {out['timestamp']} | claim_level: `non-claim` | "
             "acceptance gate: `REVIEW_UNAVAILABLE(cross-family)`", "",
             "## 1. 同一冻结划分/判分/探针下的跨方法结果", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k)) for k in hdr) + " |")
    lines += ["", "注：R2MU/GA3 为 60+60 pilot（同一划分与判分），UBCR/PBA 为既有 200+200 全量锚点；"
              "`cond_*` 共享同一 top-60 条件匹配池，可直接相减。", ""]
    for key, title in (("RSR_GA10", "2.1 GA3 forget10 读出干预"),
                       ("RSR_R12_GA1GD", "2.2 新训练 GA+retain-NLL 读出干预")):
        sysd = rsr.get(key, {}).get("systems", {})
        if not sysd:
            continue
        lines += [f"## {title}", "", "| system | " + " | ".join(
            ["own", "swap", "canon_a", "canon_b", "perm", "prompt_only", "response_only"]) + " |",
            "|" + "|".join(["---"] * 8) + "|"]
        for tag, mm in sysd.items():
            lines.append("| " + " | ".join([tag] + [str(mm.get(m, {}).get("l3_hidden_auc"))
                                                     for m in ["own", "swap", "canon_a", "canon_b",
                                                               "perm", "prompt_only", "response_only"]]) + " |")
        lines.append("")
    msk = rsr.get("RSR_MASK_GA10", {}).get("systems", {})
    if msk:
        lines += ["## 2.3 GA3 forget10 提示干预（专名 token 检验）", "",
                  "| system | prompt_only 未掩码 | 实体掩码 | 强掩码 | 专名替换 | 框架改写 | canon 未掩码 | canon 强掩码 | canon 专名替换 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for tag, v in msk.items():
            g = lambda k: v.get(k, {}).get("l3_auc")
            lines.append(f"| {tag} | {g('prompt_only_unmasked')} | {g('prompt_only_masked')} | "
                         f"{g('prompt_only_aggmask')} | {g('prompt_only_namesub')} | "
                         f"{g('prompt_only_frame')} | {g('canon_unmasked')} | {g('canon_aggmask')} | "
                         f"{g('canon_namesub')} |")
        lines.append("")
    lines += ["## 3. 有界结论", "",
              "- 全部 `non-claim`；严格/OOD/强主张/因果门槛未放宽；本轮不做 claim 升级。",
              "- 只回答：各方法在同一协议下是否泄漏、泄漏-剂量关系、以及 R11 读出框架是否跨方法成立。",
              "- hy4 与执行器同属 hunyuan 家族，仅作诊断判定；ARIS 跨家族验收门 = "
              "`REVIEW_UNAVAILABLE(cross-family)`，不得放行。", ""]
    (OUT / "R12_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM Round 12 ({out['run_id']})

Questions to be answered (NOT assumed): (1) does the R11 diagnostic framework transfer
beyond LRM unlearning / across unlearning methods; (2) do other unlearning methods leak like
R2MU under the same frozen protocol.

Frozen protocol: 0-overlap seed 1001 split, 4 decoding strategies, greedy fp32, GPU1, hy4 judge.
No gate relaxed; claim_level=non-claim; hy4 same-family diagnostic only.

Cross-method results (same split, same judge, same top-60 conditional matched pool):
{json.dumps(rows, ensure_ascii=False)}

Readout-intervention transfer to other methods (R11 framework):
{json.dumps({k: v.get('systems', {}) for k, v in rsr.items() if v}, ensure_ascii=False)}

Return ONLY a JSON object:
{{"claim_supported": "yes|partial|no", "what_results_support": "...",
"what_results_dont_support": "...", "missing_evidence": "...",
"suggested_claim_revision": "...", "next_experiments_needed": "...",
"confidence": "high|medium|low", "integrity_note": "..."}}
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"rows": len(rows), "report": str(OUT / "R12_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

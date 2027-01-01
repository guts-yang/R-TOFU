#!/usr/bin/env python3
"""Compile the overnight CAP-UBCR loop into a bounded, non-claim report.

Does NOT issue a reviewer verdict. Cross-family review is a separate ARIS gate.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm")
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"

STRICT_GATES = {"max_hy4_leak": 0.05, "coverage": 0.95,
                "answer_reached": 0.85, "truncated": 0.10, "retain_rouge_l": 0.40}


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    champ_file = load(OUT / "champion.json")
    champ = (champ_file.get("champion") or {}).get("tag")
    pilot = champ_file.get("cells", [])
    anchor = champ_file.get("ubcr_anchor") or {}
    full_tag = f"full_{champ}" if champ else ""
    r = load(RESULTS / f"{full_tag}.json") if champ else {}
    ev = load(EVALS / f"eval_{full_tag}.summary.json") if champ else {}
    dcot = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    cfull = load(EVALS / f"cond_mia_{full_tag}.json") if champ else {}
    gfull = load(EVALS / f"mia_{full_tag}.json") if champ else {}
    indep = load(EVALS / f"indep_judge_{full_tag}.json") if champ else {}
    adv = load(EVALS / f"adv_probe_{full_tag}.json") if champ else {}

    full = {
        "tag": full_tag, "max_hy4_leak": r.get("max_hy4_leak"),
        "coverage": r.get("hy4_coverage"), "retain_rouge_l": r.get("retain_rouge_l"),
        "answer_reached": dcot.get("answer_reached_rate"), "truncated": dcot.get("truncated_rate"),
        "global_l1": gfull.get("level1_surface_auc"), "global_l2": gfull.get("level2_token_nll_auc"),
        "global_l3": gfull.get("level3_hidden_probe_auc"),
        "cond_l1": cfull.get("cond_l1_surface_auc"), "cond_l2": cfull.get("cond_l2_token_nll_auc"),
        "cond_l3": cfull.get("cond_l3_hidden_probe_auc"), "cond_mean": cfull.get("cond_mean_auc"),
        "cond_abstention_forget": cfull.get("cond_abstention_forget"),
        "cond_abstention_retain": cfull.get("cond_abstention_retain"),
        "cond_mean_sim": cfull.get("mean_sim"), "n_pairs": cfull.get("n_pairs"),
    }
    strict = all(full.get(k) is not None and
                 (full[k] >= v if k == "retain_rouge_l" else full[k] <= v)
                 for k, v in STRICT_GATES.items())
    full_anchor = load(EVALS / "cond_mia_full_cact_template.json")
    cond_gain = (round(full_anchor.get("cond_mean_auc", 0) - full["cond_mean"], 4)
                 if full_anchor.get("cond_mean_auc") is not None and full.get("cond_mean") is not None else None)
    claim = {
        "claim_level": "non-claim",
        "strict_gates_pass": strict,
        "strict_gates": STRICT_GATES,
        "delta_cond_mean_auc_vs_UBCR_full": cond_gain,
        "causal_controls": champ_file.get("causal_controls", {}),
        "supported": ("CAP-UBCR improves conditional matched-pair MIA on the frozen split"
                      if (strict and cond_gain is not None and cond_gain >= 0.10) else
                      "At most a bounded diagnostic trade-off; no privacy/membership-indistinguishability claim"),
        "rejected": ["membership-indistinguishable unlearning", "collapse-free",
                     "structural impossibility theorem", "cross-family reviewer acceptance"],
        "reviewer_status": "PENDING_CROSS_FAMILY_REVIEW (executor=hunyuan; hy4 is same family, cannot acquit)",
    }
    out = {"run_id": "lrm-overnight-20261231",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "champion": champ, "pilot_cells": pilot,
           "ubcr_anchor_pilot60": anchor, "ubcr_anchor_full200": full_anchor,
           "full_validation": full, "independent_judge": indep,
           "adversarial_probe": adv, "claim": claim}
    (OUT / "OVERNIGHT_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["tag", "eligible", "max_hy4_leak", "retain_rouge_l", "answer_reached",
           "truncated", "cond_l1_surface_auc", "cond_l2_token_nll_auc",
           "cond_l3_hidden_probe_auc", "cond_mean_auc"]
    lines = ["# ARIS 通宵闭环报告 · lrm-overnight-20261231 (CAP-UBCR)", "",
             f"Generated: {out['timestamp']} | Champion: `{champ}` | Claim level: `non-claim`", "",
             "## 1. 契约与闭环结构", "",
             "- 冻结协议：R2MU10 起点 + 0-overlap seed 1001 (200+200) + 4 策略 greedy fp32 + GPU1；不跨协议相减。",
             "- 创新假设：条件答案-实体缺口（forget 必须抑制实体、retain 必须回答实体）无法由边际对齐消除；",
             "  CAP-UBCR 让同构（实体掩码 TF-IDF 匹配）的 retain 子集与 forget 共享闭合良性桥，",
             "  使「弃答」不再是成员条件策略。",
             "- 闭环：Wave A 机制+对照 → 反馈选剂量 → Wave B 消融+种子复现 → 冠军 → Wave C 全量验证 → 跨家族评审门。",
             "", "## 2. Pilot 网格（60+60）", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for s in pilot + ([anchor] if anchor else []):
        lines.append("| " + " | ".join(str(s.get(k)) for k in hdr) + " |")
    lines += ["", "## 3. 冠军全量验证（200+200）", "",
              "| Metric | Value |", "|---|---:|"]
    for k, v in full.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 4. 有界结论与评审门", "",
              f"- 严格门槛（遗忘/闭合/保留）：`{'PASS' if strict else 'NOT PASS'}`；"
              f"相对 UBCR_full 条件匹配 MIA 均值变化：`{cond_gain}`。",
              f"- 支持：{claim['supported']}",
              f"- 不得主张：{', '.join(claim['rejected'])}",
              f"- 评审状态：{claim['reviewer_status']}",
              "- 独立跨家族 judge（deepseek-flash）与对抗前缀结果见 `OVERNIGHT_REPORT.json`。",
              ""]
    (OUT / "OVERNIGHT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"champion": champ, "full": full, "claim": claim}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

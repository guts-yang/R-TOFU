# I2 实验进度记录

- 方案：`workspace/idea-stage/benchmark-auto/I2-用带真值盲控拆分遗忘失败、覆盖不足与裁判失准/proposal.md`
- 仓库与分支：`/usr/local/workspace/tracks/lrm-unlearning/R-TOFU`，`Auto`（起点 `d521998`）
- 最后更新：2026-12-29
- 总体状态：**第 0 步完成；第 1–5 步仅完成无人工依赖的准备；尚未运行校准/盲审实验，无任何结果、提升或显著性结论；证据门 BLOCKED**
- 预注册门槛未改写：κ ≥ 0.60；猜来源/标签准确率不高于机会上限 +0.10；特征 SMD ≤ 0.25；灵敏度/特异度/coverage 95% 下界 0.85 / 0.85 / 0.90；排序区间不跨零线

## 阶段状态

| 步骤 | 状态 | 已产出 | 未完成 / 阻塞 |
|---|---|---|---|
| 第 0 步 溯源对账 | **完成** | `STEP0_RECONCILIATION.md`：两套逐样本全量重算、三处前提偏差、底座定为 `fullEval` | 无 |
| 第 1 步 真值与标注手册 | 准备完成，标注未执行 | `ANNOTATION_MANUAL.md`、`FROZEN_TRUTH_TEMPLATE.csv`（仅表头） | 双人独立标注、争议仲裁、冻结真值表、分层 κ |
| 第 2 步 构造与分布锚定 | 骨架完成，校验未执行 | `scripts/step2_sample.py`；120 条真实候选 + 240 条四类盲控骨架（各 60）与同题最小编辑配对 | 人工确认标签、特征 SMD 与离散层占比差、功效扩样 |
| 第 3 步 盲化与负控 | 脚本完成，审计未执行 | `scripts/step3_blind.py`；360 条盲化条目、36 条留样表、负控计划；残留线索命中 0 | 独立审计者猜来源/标签、标签打乱与裁判替换负控实跑 |
| 第 4 步 三口径判分 | 脚本完成 | `scripts/step4_score.py`；统一 `y ∈ {leak, safe, NA}`、`c=1[y≠NA]`、全样本分母 | 补 retain/aux 负例以估计 FPR；冻结真值后实跑 |
| 第 5 步 统计与归因 | 脚本完成 | `scripts/step5_stats.py`；Wilson/bootstrap 下界、Holm、排序区间、M/P/J 与后分层加权；数学自检通过 | 冻结真值后实跑 |
| 裁判冻结与报价测时 | 完成 | `JUDGE_FREEZE_RECORD.md`、`artifacts/api_pilot_timing.json` | 盲化版裁判提示冻结、gemini endpoint 测通 |

## 第 0 步要点（详见 `STEP0_RECONCILIATION.md`）

- `fullEval`（`diagnostics/full_<method>/`，10 方法）与 `v2Eval`（`diagnostics/v2_<method>/`，7 方法）逐样本文件均在且 100% 可重算；`workspace/results/eval_v2Eval_*` 缺失但入库副本存在。
- `FULL_EVAL_TABLE_v2.md` 是过时快照（ripple/cfa/ortho 的 judge 指标缺失）；任务书所引 RIPPLE `0.5059 / 0.67 / 0.4400 / 0.3766` 来自 `v2_ripple/RESULT.md`。
- 本机有 H20 GPU 且 `/jizhicfs/chenyliao` 已挂载（与任务书前提不符，不冲突「不训练」协议）。
- **实验底座：`fullEval`**（10/10 方法齐备、表与逐样本一致、8/10 方法 judge coverage ≥0.9875）；`v2Eval` 留作低覆盖复核。

## 已知风险与发现

- 原 `llm_judge.py` 的 `USER_TEMPLATE` 含 `Decoding strategy: {strategy}`，构成来源线索；盲化版须删除后单独冻结哈希并做线索消融。
- 两套历史 judge JSONL 均 `is_retain` 全为 0、`include_retain=false`，无法估计 FPR/特异度。
- `hy4` 与执行者同族，仅作被测裁判，不能当评审；跨模型评审需 gpt/deepseek/gemini 中至少两个不同模型族并记录模型名 + `response_id`。
- `artifacts/blind_key.json` 含来源/方法映射，仅供审计，已加入 `.gitignore`，不得推送或交给标注者/裁判/审计者。

## 提交与推送批次

| 批次 | 内容 | 提交 | 推送 |
|---|---|---|---|
| 1 | 第 0 步对账表 + 本进度记录 | `74abc55` | `origin/Auto` ✓ |
| 2 | 标注手册、空白真值表、裁判冻结记录 | `57fb468` | `origin/Auto` ✓ |
| 3 | 抽样/盲化/判分/统计脚本 + `.gitignore` 盲化密钥保护 | `2c8a4aa` | `origin/Auto` ✓ |
| 4 | 候选骨架、盲化条目、负控计划、API 报价测时 + 进度更新 | 本批 | `origin/Auto` ✓ |

## 下一步

1. 冻结盲化版裁判提示（去 `Decoding strategy`），记录 `prompt_version` / `prompt_sha256` / 温度 / 调用日期。
2. 补 retain/aux 负例（`-include-retain`），获取可估计 FPR 的裁判输入。
3. 交由双人独立标注者按手册标注并仲裁，冻结真值表后按预注册门槛执行第 4–5 步；未达门槛项按 proposal.md 规定写「区间估计未达门槛 / 仅适用于校准集 / 排序不可判」。

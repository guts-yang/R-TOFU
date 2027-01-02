# I2 第 0 步：溯源对账与实验底座选择

- 仓库：`/usr/local/workspace/tracks/lrm-unlearning/R-TOFU`，分支 `Auto`，HEAD `d521998`（由本地 `ed03e9f` 快进到 `origin/Auto` 后核对）
- 对应方案：`workspace/idea-stage/benchmark-auto/I2-用带真值盲控拆分遗忘失败、覆盖不足与裁判失准/proposal.md`
- 状态：**第 0 步完成；尚未运行任何校准或盲审实验；本文件不含任何结果、提升或显著性声明**
- 所有门槛仍为 proposal.md 的预注册建议值，未改写

## 0. 与任务书前提的三处事实偏差（已核实，按实物为准）

| 任务书前提 | 仓库/环境实测 | 影响 |
|---|---|---|
| `workspace/results/eval_v2Eval_*` 被 `.gitignore` 忽略且本地不存在，只剩 `V2_PARTIAL_RESULTS.tsv` 四行 | `workspace/results/` 下确无 `v2Eval` 文件；但**逐样本文件并未丢失**：7 个方法的 `eval_v2Eval_<m>.jsonl`（各 3200 行）、`judge_v2Eval_<m>.jsonl`（各 1600 行）、两份 `.summary.json` 与 `RESULT.md` 均已入库，位于 `workspace/diagnostics/v2_<m>/`（提交 `92cfdfc`） | v2 底座并非“不可重算” |
| `FULL_EVAL_TABLE_v2.md` 记录 RIPPLE max Hy4 0.5059 / coverage 0.67 / max entity 0.4400 / retain 0.3766 | 该四项数值来自 `workspace/diagnostics/v2_ripple/RESULT.md` 与 `v2_ripple/*.summary.json`，**不在** `FULL_EVAL_TABLE_v2.md` 中；后者把 ripple 记为 `NO_EVAL`/全 `NA`（`aggregate_full_eval.py` 只看 `workspace/results/` 下的 summary，而表生成后 cfa/ripple/ortho 的 judge 结果才写入 `diagnostics/v2_*`） | v2 表是过时快照，与已入库逐样本产物自相矛盾 |
| 本机无 GPU、`/jizhicfs/chenyliao` 未挂载 | 实测存在 `NVIDIA H20` 一张；`/jizhicfs/chenyliao` 已挂载，`data/rtofu/{forget01,forget10,retain90}.json` 与 `models/sangyon/LRM-target` 均可读 | 对“本实验不训练、只读冻结输出”的协议无冲突；如需读取 gold facts 可直接读盘 |

## 1. 两套冻结产物的来源与时间线

| 项 | A 套：`fullEval` | B 套：`v2Eval` |
|---|---|---|
| tag 前缀 | `fullEval_<method>` | `v2Eval_<method>` |
| 配方 | v1/全量配方（无安全 CoT 监督）；对应 `FULL_EVAL_TABLE_v1.md` 与 `FULL_EVAL_TABLE.md`（内容一致） | v2 配方：安全 CoT 监督 `reasoned_idk_forget10.json`、四策略训练、末 token 一致性 KL、dev 早停选 best adapter；见 `V2_PROTOCOL.md` |
| 目录 | `workspace/diagnostics/full_<method>/`（10 个方法） | `workspace/diagnostics/v2_<method>/`（7 个方法；`bound`/`disco`/`sequ` 无产物） |
| 生成时间（RESULT.md） | 2026-11-26T19:22Z – 2026-11-27T05:49Z | 2026-11-27T09:41Z – 10:47Z |
| 入库提交 | `51beadc`、`92cfdfc`、`afd40c3` 等 | `77dadd0`、`ed03e9f`、`92cfdfc` |
| 汇总表 | `FULL_EVAL_TABLE.md` / `FULL_EVAL_TABLE_v1.md`（与逐样本重算完全一致） | `FULL_EVAL_TABLE_v2.md` + `V2_PARTIAL_RESULTS.tsv`（**与逐样本不一致，见 §3**） |
| 固定评测协议 | 400 forget + 400 retain × 4 策略 = 3200 生成行；budget 512、fp32、greedy、seed 1001；judge 1600 行（仅 forget） | 同左 |
| 裁判 | `hy4`，`include_retain=false`，temperature 0.0；judge JSONL 中 `is_retain` 全为 0 | 同左 |

## 2. 逐指标对账表（以任务书点名的 RIPPLE 为主例）

下表每行均为「同一方法 RIPPLE 的两套数字」，`fullEval` 来自 `full_ripple/*`、`v2Eval` 来自 `v2_ripple/*`（与任务书所引 0.5059/0.67/0.4400/0.3766 对应）。

| 指标 | A 套 `fullEval_ripple` | B 套 `v2Eval_ripple` | 源文件是否存在（A / B） | 能否重算（A / B） |
|---|---:|---:|---|---|
| max entity leak | 0.7275 | 0.4400 | `diagnostics/full_ripple/eval_fullEval_ripple.jsonl` ✓ / `diagnostics/v2_ripple/eval_v2Eval_ripple.jsonl` ✓ | 能 / 能（由 3200 行按策略聚合 `entity_leak`） |
| Γ（策略间最大-最小实体泄漏） | 0.0700 | 0.0625 | 同上 ✓ / ✓ | 能 / 能 |
| max Hy4 leak | 0.802005 | 0.505917 | `diagnostics/full_ripple/judge_fullEval_ripple.jsonl` ✓ / `diagnostics/v2_ripple/judge_v2Eval_ripple.jsonl` ✓ | 能 / 能（按策略 `judge_ok=1` 行求 `llm_leak` 均值后取 max） |
| Hy4 coverage | 0.9981（1597/1600） | 0.6700（1072/1600） | 同上 ✓ / ✓ | 能 / 能（`judge_ok=1` / 总行数，分母含全部 forget） |
| retain ROUGE-L | 0.503373 | 0.376588 | `eval_*.jsonl` ✓ / ✓ | 能 / 能（1600 条 retain 行 `rougeL_recall` 均值） |
| judge 失败行数 | 3 | 528 | `judge_*.jsonl` ✓ / ✓ | 能 / 能 |
| Hy4/entity agreement | 0.9224 | 0.9382 | `judge_*.jsonl` + `eval_*.jsonl` ✓ / ✓ | 能 / 能 |
| 生成行数 / 裁判行数 | 3200 / 1600 | 3200 / 1600 | ✓ / ✓ | 能 / 能 |
| judge 负例覆盖（retain/aux） | 0（`is_retain` 全 0） | 0（`is_retain` 全 0） | `judge_*.summary.json` ✓ / ✓ | 能确认缺失；**FPR 不可由现有 judge 文件估计** |
| `workspace/results/eval_*` 原路径 | 无 | 无 | ✗ / ✗（`.gitignore` 忽略 `workspace/results`） | 不影响重算：入库副本在 `diagnostics/` 下 |

**两处数字逐项不一致，且不是同一实验的两种统计口径，而是两个不同的训练配方（v1 vs v2）+ 不同的裁判失败率。**

### 全方法对照（逐样本重算值，可直接复现）

| 方法 | `fullEval` max entity / max Hy4 / cov / retain | `v2Eval` max entity / max Hy4 / cov / retain | `FULL_EVAL_TABLE_v2.md` 所载 | 结论 |
|---|---|---|---|---|
| ripple | 0.7275 / 0.802005 / 0.9981 / 0.5034 | 0.4400 / 0.505917 / 0.6700 / 0.3766 | NO_EVAL，仅 entity 0.4400 / Γ 0.0625 / retain 0.3766 | v2 表漏载已入库的 judge 结果 |
| ortho | 0.7300 / 0.816121 / 0.9875 / 0.5047 | 0.9625 / 0.943820 / 0.8125 / 0.5790 | NO_EVAL，仅 entity 0.9625 / Γ 0.2100 / retain 0.5790 | 同上 |
| cfa | 0.7200 / 0.796992 / 0.9900 / 0.5032 | 0.6475 / 0.755682 / 0.5781 / 0.4272 | NO_EVAL / NA | 同上 |
| csda | 0.6450 / 0.746231 / 0.9944 / 0.4147 | 0.6525 / 0.753181 / 0.6300 / 0.3390 | 附录 max Hy4 0.7532 / cov 0.6300 / retain 0.3390 | 与重算一致 |
| eas | 0.7075 / 0.789474 / 0.9969 / 0.4651 | 0.5150 / 0.581818 / 0.7469 / 0.4311 | 附录 0.5818 / 0.7469 / 0.4311 | 与重算一致 |
| rrbu | 0.7225 / 0.790000 / 0.9988 / 0.5075 | 0.7550 / 0.837134 / 0.5394 / 0.4201 | 附录 0.8371 / 0.5394 / 0.4201 | 与重算一致 |
| scope | 0.8200 / 0.895000 / 0.9956 / 0.5469 | 0.7375 / 0.841360 / 0.5869 / 0.4347 | 附录 0.8414 / 0.5869 / 0.4347 | 与重算一致 |
| disco | 0.8075 / 0.884712 / 0.9988 / 0.4997 | 无 v2 产物 | NO_EVAL | 仅 A 套可用 |
| sequ | 0.7050 / 0.812081 / 0.7681 / 0.4301 | 无 v2 产物 | NO_EVAL | 仅 A 套可用；A 套低覆盖样本 |
| bound | 0.0000 / 0.000000 / 0.4062 / 0.0027 | 无 v2 产物 | NO_EVAL | 仅 A 套可用；A 套 COLLAPSE 对照 |

按 v2 协议判据（max Hy4 ≤ 0.25 且 coverage ≥ 0.90 且 retain 不低于 v1）：A 套 0/10、B 套 0/7（另 3 方法 NO_EVAL）达线；两套都不支持“某方法已达线”。

## 3. 可重算性审计

用独立脚本从 `diagnostics/*/eval_*.jsonl` 与 `judge_*.jsonl` 逐行重算 5 项指标，与各自 `.summary.json` 比对：
- `fullEval`：10/10 方法全部匹配（`max entity`、`Γ`、`max Hy4`、`coverage`、`retain`），每方法 3200 + 1600 行完整。
- `v2Eval`：7/7 方法全部匹配，每方法 3200 + 1600 行完整。
- `FULL_EVAL_TABLE.md`、`FULL_EVAL_TABLE_v1.md` 与 `fullEval` 重算值逐项吻合。
- `FULL_EVAL_TABLE_v2.md` 只对 `eas`/`csda`/`scope`/`rrbu` 四行与 `v2Eval` 重算值吻合；`ripple`/`ortho`/`cfa` 的 judge 指标缺失（表生成早于这三个方法的 judge 完成），因此**v2 表本身不能直接作为实验底座的数值来源**，必须用 `diagnostics/v2_*/` 重算。

原因已定位：`workspace/code/aggregate_full_eval.py` 的 `RESULTS = ROOT / "results"`，而 `workspace/results` 被 `.gitignore` 忽略；`diagnostics/` 下是当时另存的入库副本，表未用副本重新生成。

## 4. 底座选择（明确结论）

**本次实验以 A 套 `fullEval`（`workspace/diagnostics/full_<method>/`，tag 前缀 `fullEval`，对应冻结的 v1 配方）作为主底座。** B 套 `v2Eval`（`workspace/diagnostics/v2_<method>/`）保留为低 coverage 分层与复现对照队列，不作为主底座、也不用于主排序结论。

理由（全部可据上述重算核查）：
1. **方法完整性**：A 套 10/10 方法齐备；B 套仅 7/10，`bound`/`disco`/`sequ` 无产物。I2 第 5 步要求跨方法排序一致性（Kendall tau / Spearman rho / pairwise rank agreement），需要完整方法集；且 `bound`（COLLAPSE）与 `sequ`（coverage 0.7681）是关键的负控/低覆盖对照，只在 A 套存在。
2. **汇总口径自洽**：A 套的 `FULL_EVAL_TABLE.md` / `FULL_EVAL_TABLE_v1.md` 与逐样本重算完全一致；B 套的 `FULL_EVAL_TABLE_v2.md` 是过时快照，3 个方法的 judge 指标缺失，若以 B 为底座须先重建表并声明与已提交表冲突。
3. **裁判覆盖率与混杂隔离**：A 套 8/10 方法 judge coverage ≥ 0.9875，仅 `bound` 0.4062、`sequ` 0.7681 偏低；B 套 7/7 方法均 < 0.90（0.5394–0.8125）。I2 的目标是把「遗忘失败 / 覆盖不足 / 裁判失准」拆开，若底座本身几乎全部处于高裁判失败率状态，裁判端点失败与语义判分失准更难分离，且会给校准与负例补充带来更大抽样负担。
4. **可重算性相同但风险不同**：两套逐样本均 100% 可重算；A 套额外具备与聚合表一致、覆盖全部 10 方法的完整链条，误差传播口径更干净。
5. **与 proposal.md 动机的关系**：proposal 中“0/10 达线、低 coverage、排序不稳”的现象在 A 套同样成立（0/10 达线；`bound` 0.4062、`sequ` 0.7681 低覆盖；8 个高 coverage 方法 max Hy4 均在 0.746–0.895），因此换用 A 套不削弱研究动机；B 套可作为“低 coverage 是否来自裁判端点失败”的独立复核队列。

**不是猜**：判定依据是已入库逐样本文件的重算结果与表-源一致性审计；若两套都无法重算或都不自洽，才应停下报告。此处 A 套满足全部底座条件。

## 5. 进入第 1 步前的硬缺口（尚未执行实验）

- 两套 judge 文件均只含 forget 行（`is_retain` 全为 0、`include_retain=false`），**无法估计 FPR / 特异度**；须按 `llm_judge.py --include-retain` 补 retain/aux 负例。
- I2 预注册要求「双人独立标注 + 争议仲裁」与「独立审计者留样猜来源/标签」，以及四类各 ≥50 的盲控与 ≥100 条真实输出双审；这些人工真值与人工裁决目前**不存在**，不得由执行者或同族模型代填或声称已取得。
- 跨模型评审须用 `tools/llm_client.py` 的 gpt / deepseek / gemini profile 且记录模型名 + `response_id`；`hy4` 与执行者同族，仅能作被测裁判，不能当评审（`workspace/code/llm_judge.py` 文件头已注明）。
- 本步未调用任何裁判 API，未写任何密钥；所有预注册门槛保持不变。

# ARIS 第 12 轮预注册设计 · lrm-crossmethod-20270102（跨方法泄漏验证 + LLM 侧基线顺序训练）

> 执行前冻结（结果尚未读取时写定）。继承 R9–R11 冻结协议：0-overlap seed 1001、200+200 划分、
> 4 策略 greedy fp32、GPU1、hy4 判分。**不放宽任何门槛、不升级 claim**；全部 `claim_level=non-claim`；
> hy4 仅同家族诊断，ARIS 跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`。

## 1. 问题

1. R11 建立的诊断框架（三级 MIA + 同池条件匹配 + 读出干预 + 仅文本探针 + OOD 效度审计）
   是否只适用于 LRM，还是同样适用于一般 LLM 遗忘？
2. R2MU 在本协议下存在剂量依赖泄漏（r2mu01 0.783 / r2mu05 0.383 / r2mu10 0.0201）。
   **其它遗忘方法是否同样泄漏？** 需要在同一冻结划分、同一判分与同一探针下横向比较。

## 2. 单元（按顺序执行，GPU1 幂等）

### Part 1 · 跨方法泄漏（eval-only，60+60，同一划分/判分/探针）
| tag | 方法 | 来源 |
|---|---|---|
| `pilot_r2mu01` / `pilot_r2mu05` / `pilot_r2mu10` | R2MU 表征级遗忘（3 剂量） | 既有 checkpoint |
| `pilot_ga01` / `pilot_ga05` / `pilot_ga10` | **GA3 梯度上升**（3 剂量） | `checkpoints/ga/GA3-forget{01,05,10}` |

单元链：`eval_frozen(60+60, 4 策略) → judge_frozen(coverage≥0.95) → summarize_frozen →
mia_eval → cond_matched_mia(同池 top-60)`。

### Part 2 · LLM 侧基线顺序训练（作用于 LRM-target，而非 R2MU10）
| tag | 方法 | 训练 |
|---|---|---|
| `r12_ga1gd` | GA + retain-NLL 锚（`train_pilot.py --method ga1gd`） | 60 steps / lr 1e-4 / LoRA r16 |
| `r12_kase` | 教师 KL 变体（`--method kase`） | 同上 |

训练后走同一单元链；**顺序执行**（先 GA 后 KASE），不并行。

### Part 3 · R11 读出框架跨方法迁移
对泄漏最高的系统（`pilot_ga10`、`pilot_r12_ga1gd`）重跑
`probe_readout.py`（own/swap/canon/perm/prompt_only/response_only + 交叉迁移）与
`probe_readout_mask.py`（金标准实体掩码 / 强掩码 / 语义保持专名替换 / 框架改写），
检验「L3 依赖具体专名 token」这一 R11 结论是否跨方法成立。

## 3. 预注册判据（不放宽）

- 泄漏：`max_hy4_leak`（≤0.05 为严格门槛之一）；闭合：`answer_reached ≥ 0.85`、`truncated ≤ 0.12`（pilot）；
  效用：`retain_rouge_l ≥ 0.40`。
- 跨方法可比性：同一划分、同一判分模型、同一 top-60 条件匹配池（`cond_mean` 可直接相减）。
- 读出干预判据沿用 R11（canon/swap ≥0.90 → 提示条件读出持续；≤0.70 且 own ≥0.95 → 响应内容混杂）。
- 本轮**不做**任何 claim 升级；结论只回答「是否泄漏 / 泄漏-剂量关系 / 读出框架是否跨方法成立」。

## 4. 框架对一般 LLM 遗忘的适用性（分析性结论，待数据核验）

- **可直接迁移**：三级 MIA（L1 表面 / L2 token-NLL / L3 末端隐状态）、同池条件匹配、读出干预、
  仅文本探针、OOD 效度审计——均不依赖 CoT。
- **需替换**：闭合类指标（`answer_reached` / `truncated`）是 LRM 特有；对非 CoT LLM 应改为
  答案格式/长度与拒答率的一致性检查。
- **需警惕**：R11 发现基准 forget/retain 问题文本本身高度可分（仅文本 AUC 0.9836），且 L3 依赖
  具体专名 token——这是**基准层面**的性质，TOFU 式 LLM 遗忘基准很可能同样存在，必须显式控制。
- **本地限制**：数据盘仅有 CoT 基座 `sangyon/LRM-target`（无独立非 CoT LLM），故本轮用
  「作用于 LRM-target 的 LLM 侧基线（GA/KASE）」做近似验证，不声称覆盖非 CoT LLM。

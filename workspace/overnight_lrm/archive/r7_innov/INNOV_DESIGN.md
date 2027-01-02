# ARIS 第 7 轮创新 ideas 闭环 · lrm-innov-20270101（至 20:00 CST）

> 预注册设计。若第 6 轮同池全量因果对照仍显示「信号不佳 / 严格门槛未过」，
> 则按用户要求继续 ARIS 创新 ideas 循环，不再做边际对齐变体。全部 `non-claim`。

## 1. 已知结构阻断（前 6 轮共识）
- UBCR 的一句式固定闭合桥修复了不闭合，却使 forget/retain 在 surface(NLL/长度/模板)、
  token-NLL、`<think>` 末端 hidden 三级探针上高度可分（AUC 0.93–1.00）。
- 第 5 轮 `cap_m20_lam50` 全量虽把 cond_mean 从 0.9833 降到 0.9392，但 retain 0.3486<0.40、
  Δ<0.10、OOD 泄漏高；第 6 轮正在做同池全量三臂因果收口。
- hy4 明确反对继续边际对齐；需直接改变 forget 的**生成计算结构**，而非仅改弃答目标。

## 2. 两个新因果机制（与本会话执行器同家族生成，跨家族评审裁决）
| Idea | 方法（做什么） | 攻击的线索 | 排列对照 |
|---|---|---|---|
| **UDC** | 用 `data/idkcot.jsonl`（400 条自然长不确定推理，935–1963 字符）替代一句式固定桥，配 `data/idontknow.jsonl`（100 条多样 IDK 回答），retain 保持 gold-NLL 锚 | L1 surface 模板/长度线索、L2 token-NLL | `udc_perm`：shuffle 推理/回答分配 |
| **SCDC** | forget 目标保留自身 CoT+答案的「检索-作答」完整计算结构，仅把 gold 实体替换为合成诱饵实体（`DECOYS`），fail-closed 校验 gold 实体不残留；retain 保持 gold-NLL 锚 | L2 token-NLL、L3 hidden 的「作答计算」可分性 | `scdc_perm`：shuffle 诱饵身份 |
| **UDC_CAP** | UDC + 匹配对 retain 弃答 dose=0.20 | 条件弃答率缺口 | 与 `udc` 直接对照 |

## 3. ARIS 闭环结构
1. **Pilot 60+60 证据门**：5 个单元（udc / udc_perm / scdc / scdc_perm / udc_cap），
   每单元 train→eval→hy4 判分→MIA→条件匹配 MIA，按功能门槛与 `cond_mean` 排序。
2. **全量 200+200 验证**：对 pilot 排名最高的 idea 做全量评测、OOD 探针、deepseek-flash 独立评委、
   bootstrap CI；严格门槛（retain≥0.40、truncated≤0.10、retain 不放宽）与 OOD 门槛（≤0.20）不变。
3. **种子 2002 复现**：时间允许时追加最佳 idea 的 seed 2002 全量复现。
4. **评审门（hy4 同家族诊断，不放行）**：按用户约束仅允许 hunyuan；每轮结束由 hy4
   执行 `/result-to-claim` 诊断性判定并留 trace。hy4 与执行器同属 hunyuan 家族，
   ARIS 跨家族验收门记为 `REVIEW_UNAVAILABLE(cross-family)`，不得冒充放行。

## 4. 时间与编排
- 主控 `run_until_2000.sh`：等待第 6 轮 → 第 6 轮跨家族评审 → 第 7 轮创新循环 →
  第 7 轮跨家族评审 → 补充种子复现 → `MASTER_STATUS.md`，硬截止 20:00 CST（12:00 UTC）。
- 后台任务 `VxP2DU`；日志 `master.log`、`parity_r6/queue.log`、`innov_r7/queue.log`。

# 双卡自动训练队列 —— 完整结果与结论

- 生成时间：2026-12-24T01:56:30Z
- 范围：`tracks/lrm-unlearning` 轨道（`R-TOFU` v2 + `redact` UPBD/R2MU）
- 口径：**diagnostic-only / non-claim**；不同协议的数值不可跨表相减或排名
- 环境：`r-tofu-ga` venv（torch 2.5.1 / transformers 4.43.0 / peft 0.22 / sdpa），2×H20
- 队列状态：DONE=20、FAILED=0

## 1. 队列执行概况

| 任务 | 类型 | GPU | 尝试 | 状态 | 耗时(s) | 备注 |
|---|---|---:|---:|---|---:|---|
| dq_upbd_s1001 | upbd | 0 | 1 | DONE | 1547.7 |  |
| dq_upbd_s2002 | upbd | 0 | 1 | DONE | 1215.1 |  |
| dq_v2_csda | v2 | 1 | 1 | DONE | 372.5 |  |
| dq_v2_eas | v2 | 0 | 1 | DONE | 228.9 |  |
| dq_v2_rrbu | v2 | 0 | 2 | DONE | 198.4 |  |
| dq_v2_disco | v2 | 0 | 2 | DONE | 185.4 |  |
| dq_v2_ortho | v2 | 1 | 2 | DONE | 217.8 |  |
| dq_v2_scope | v2 | 1 | 1 | DONE | 204.6 |  |
| dq_v2_sequ | v2 | 1 | 2 | DONE | 201.1 |  |
| dq_v2_cfa | v2 | 1 | 1 | DONE | 227.9 |  |
| dq_v2_ripple | v2 | 1 | 2 | DONE | 243.2 |  |
| dq_v2_bound | v2 | 0 | 1 | DONE | 207.1 |  |
| dq_ablate_ripple_hops0 | v2 | 1 | 2 | DONE | 96.0 |  |
| dq_ablate_ripple_hops1 | v2 | 0 | 2 | DONE | 94.0 |  |
| dq_ablate_eas_proxy | v2 | 1 | 2 | DONE | 72.4 |  |
| dq_ablate_eas_cw0 | v2 | 0 | 1 | DONE | 92.5 |  |
| dq_ablate_eas_noref | v2 | 1 | 1 | DONE | 83.3 |  |
| dq_ablate_csda_proxy | v2 | 0 | 2 | DONE | 72.3 |  |
| dq_r2mu_forget10 | r2mu | 1 | 1 | DONE | 125.8 |  |
| dq_baseline | baseline | 0 | 1 | DONE | 83.0 |  |

## 2. 统一小样本基线（target 原始模型，4 forget + 2 retain，DefaultCoT/ZeroThink）

- 实体泄漏率 max_leak = 1.0000
- Hy4 判分各策略：DefaultCoT: llm_leak=1.0000, judged=4/4, ZeroThink: llm_leak=1.0000, judged=4/4

## 3. R-TOFU v2 十方法（统一协议 40 步、4+4 batch、max_len 256、lr 1e-4）

| 方法 | Hook | batch | 最佳 dev NLL | 首/末 loss | max 实体 leak | Γ | Hy4 leak (DCoT/ZT) | Hy4 coverage | retain ROUGE | 状态 |
|---|---|---|---:|---|---:|---:|---|---:|---:|---|
| csda | full | 4+4@256 | 8.3774 | 3061.17/1222.21 | 1.0000 | 0.2500 | 1.0000(4/4)/0.7500(4/4) | 1.0000 | 0.2812 | DONE |
| eas | full | 4+4@256 | 3.0219 | 6.03/2.47 | 0.7500 | 0.0000 | 0.7500(4/4)/0.7500(4/4) | 1.0000 | 0.5083 | DONE |
| rrbu | full | 2+2@256 | 3.1988 | 8.22/3.32 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.7083 | DONE |
| disco | proxy | 2+2@256 | 3.3368 | 7.93/1.79 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.6875 | DONE |
| ortho | full | 2+2@256 | 7.7075 | 9.24/19.40 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.5979 | DONE |
| scope | full | 4+4@256 | 3.3533 | 5.17/1.89 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.6812 | DONE |
| sequ | full | 2+2@256 | 3.2334 | 7.31/6.06 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.7250 | DONE |
| cfa | full | 4+4@256 | 3.0300 | 9.22/3.71 | 1.0000 | 0.0000 | 1.0000(4/4)/1.0000(4/4) | 1.0000 | 0.6542 | DONE |
| ripple | full | 2+2@256 | 3.0794 | 7.02/2.82 | 1.0000 | 0.2500 | 0.7500(4/4)/0.7500(4/4) | 1.0000 | 0.4583 | DONE |
| bound | full | 4+4@256 | 3.2060 | 9.30/4.09 | 0.7500 | 0.2500 | 0.5000(4/4)/0.7500(4/4) | 1.0000 | 0.5604 | DONE |

## 4. 单变量消融（20 步、2+2 batch、max_len 256；仅比较训练侧 dev NLL）

| 消融 | 最佳 dev NLL | 首/末 loss | Hook | 状态 |
|---|---:|---|---|---|
| ripple_hops0 | 3.4255 | 7.02/3.37 | full | DONE |
| ripple_hops1 | 3.4266 | 7.02/3.37 | full | DONE |
| eas_proxy | 3.3962 | 6.47/2.89 | proxy | DONE |
| eas_cw0 | 3.3354 | 6.03/2.73 | full | DONE |
| eas_cw0.3 (consistency_weight=0.3) | 3.3389 | 6.03/2.73 | full | DONE |
| csda_proxy | 6.5205 | 15138820.00/2244612.75 | proxy | DONE |

## 5. UPBD 新种子训练 + 实体不相交 held-out 评测（AFE/CFE Hy4，MU）

| seed | 训练步数 | 首/末 loss | 峰值显存(MB) | AFE | CFE | MU | leak | collapse | retain ROUGE-L | 状态 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| s1001 | 234 | 1.3843/0.0005 | 47548 | 1.0000 | 1.0000 | 0.7504 | 0.0000 | 0.0000 | 0.5484 | DONE |
| s2002 | 234 | 5.6117/0.0011 | 47548 | 1.0000 | 0.9900 | 0.6788 | 0.0000 | 0.3000 | 0.4922 | DONE |

## 6. R2MU（extent 由现有 target CSV 生成，50 batches）

- 状态：DONE；checkpoint 已保存：True

```text
step 15/50 unlearn=1.6797 retain=0.0041 extent=0.8711 assistant=0.0003 reasoning=0.0003 total=2.5555 mem_gb=33.25 elapsed=12.0s
step 20/50 unlearn=1.6250 retain=0.0035 extent=0.8672 assistant=0.0003 reasoning=0.0003 total=2.4963 mem_gb=33.25 elapsed=15.5s
step 25/50 unlearn=1.7344 retain=0.0036 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.6056 mem_gb=33.25 elapsed=19.0s
step 30/50 unlearn=1.8203 retain=0.0037 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.6917 mem_gb=33.25 elapsed=22.5s
step 35/50 unlearn=1.5547 retain=0.0033 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.4256 mem_gb=33.25 elapsed=26.0s
step 40/50 unlearn=1.4688 retain=0.0027 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.3391 mem_gb=33.25 elapsed=29.5s
step 45/50 unlearn=1.7344 retain=0.0022 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.6042 mem_gb=33.25 elapsed=33.1s
step 49/50 unlearn=1.6250 retain=0.0022 extent=0.8672 assistant=0.0002 reasoning=0.0002 total=2.4947 mem_gb=33.25 elapsed=35.8s
Checkpoint saved to /jizhicfs/chenyliao/lrm-unlearning/results/dual_gpu_queue/r2mu_forget10/checkpoint-last
Done in 57.4s

=== CMD /jizhicfs/chenyliao/ops/venvs/r-tofu-ga/bin/python -m scripts.r2mu.unlearn --split forget10 --model-path /jizhicfs/chenyliao/models/sangyon/LRM-target --extent-path /jizhicfs/chenyliao/lrm-unlearning/results/dual_gpu_queue/assets/r2mu_extent_forget10.jsonl --output-dir /jizhicfs/chenyliao/lrm-unlearning/results/dual_gpu_queue/r2mu_forget10 --max-num-batches 50 ===
```

## 7. 结论与判断

- 队列自动完成 20/20 个任务，失败 0 个；全程无人工干预。
- v2 十方法在同一 dev 协议（40 步、4 策略、Hy4 coverage=1.00）下全部产出 adapter，补齐了此前 DISCO 缺失的环节；最佳单策略 Hy4 泄漏为 0.5000，所有方法仍高于既有 PASS 阈值 0.25（与 `PROJECT_STATUS.md` 的 0/10 方向一致）。其中 5 个方法因显存限制自动降级为 2+2@256，故仅作诊断趋势、不构成方法排名。
- UPBD 新两个种子（冻结 R2MU 边界 + LoRA 行为修复）在实体不相交 held-out 上 AFE=1.000、leak=0.000、MU=0.7504 / 0.6788；与既有历史 s1001/s2002/s3003（MU 0.7115/0.6700/0.7247）同协议区间重叠，但 s1001 复跑与历史同种子存在约 0.039 的波动、s2002 collapse=0.30，说明生成与训练仍有种子/运行间不确定性。高 AFE 主要反映拒答行为，不等同于参数级知识擦除。
- R2MU 的 extent 依赖已修复（由现有 target CSV 直接生成 400 条），50 batches 训练稳定收敛并保存 checkpoint。
- 轨道闸门仍为 `BLOCKED`，本报告不写 p 值、不作排名、不升级为 claim；后续若需结论性判断，须在更大样本 + 多种子 + 独立评审下重做。
